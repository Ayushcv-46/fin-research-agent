from concurrent.futures import ThreadPoolExecutor
import statistics
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from db.session import get_db_session

client = TestClient(main_mod.app)


def test_request_id_and_payload_size_limit():
    resp = client.get("/health", headers={"X-Request-ID": "req-abc-123"})
    assert resp.headers.get("X-Request-ID") == "req-abc-123"
    data = resp.json()
    assert "database" in data and "chroma" in data and "uptime_seconds" in data

    oversized = {"ticker": "AAPL", "question": "x" * 70000}
    resp_413 = client.post("/report", json=oversized)
    assert resp_413.status_code == 413


def test_rate_limiter_returns_429_with_retry_after():
    main_mod._rate_limiter._hits.clear()
    with patch.dict("os.environ", {"RATE_LIMIT_REQUESTS": "2", "RATE_LIMIT_WINDOW_SECONDS": "60", "RATE_LIMIT_ENABLED": "true"}), \
         patch("app.main.GRAPH.invoke", return_value={"ticker": "AAPL", "question": "q", "final_report": "ok"}), \
         patch("app.main.save_report"):
        r1 = client.post("/report", json={"ticker": "AAPL", "question": "q1"})
        r2 = client.post("/report", json={"ticker": "AAPL", "question": "q2"})
        r3 = client.post("/report", json={"ticker": "AAPL", "question": "q3"})

    main_mod._rate_limiter._hits.clear()
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1


def test_duplicate_inflight_run_returns_409():
    import threading
    main_mod._rate_limiter._hits.clear()
    main_mod._inflight_runs.clear()
    started = threading.Event()
    release = threading.Event()

    def slow_invoke(state, config=None):
        started.set()
        release.wait(timeout=2.0)
        return {"ticker": state["ticker"], "question": state["question"], "final_report": "ok"}

    with patch("app.main.GRAPH.invoke", side_effect=slow_invoke), \
         patch("app.main.save_report"):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(client.post, "/report", json={"ticker": "AAPL", "question": "same question"})
            assert started.wait(timeout=2.0)
            try:
                f2 = pool.submit(client.post, "/report", json={"ticker": "AAPL", "question": "same question"})
                r2 = f2.result(timeout=2.0)
            finally:
                release.set()
            r1 = f1.result(timeout=2.0)
            statuses = sorted([r1.status_code, r2.status_code])

    assert statuses == [200, 409]


def test_reports_pagination_and_sqlite_rollback():
    resp = client.get("/reports?limit=5&offset=0")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
    assert client.get("/reports?limit=200").status_code == 422

    with pytest.raises(RuntimeError):
        with get_db_session() as session:
            assert session is not None
            raise RuntimeError("trigger rollback")


def test_sse_emits_agent_latencies_and_respects_disconnect():
    main_mod._rate_limiter._hits.clear()
    with patch("app.main.GRAPH.stream", return_value=[{"data": {"filing_id": "1"}}, {"report": {"final_report": "done"}}]), \
         patch("app.main.save_report") as mock_save:
        resp = client.get("/report/stream?ticker=AAPL&question=stream+test")

    assert resp.status_code == 200
    assert "stage_latency_ms" in resp.text
    assert "agent_latencies_ms" in resp.text
    mock_save.assert_called_once()

    main_mod._rate_limiter._hits.clear()
    with patch("app.main.GRAPH.stream", return_value=[{"data": {"filing_id": "1"}}]), \
         patch("app.main.Request.is_disconnected", return_value=True), \
         patch("app.main.save_report") as mock_save_dc:
        resp_dc = client.get("/report/stream?ticker=AAPL&question=disconnect+test")

    assert resp_dc.status_code == 200
    mock_save_dc.assert_not_called()


def test_concurrent_load_smoke():
    main_mod._rate_limiter._hits.clear()
    latencies = []

    def hit_health(_i: int) -> int:
        t0 = time.perf_counter()
        r = client.get("/health")
        latencies.append((time.perf_counter() - t0) * 1000)
        return r.status_code

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(hit_health, range(24)))
    total_s = time.perf_counter() - t_start

    assert all(c == 200 for c in codes)
    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(0.95 * len(latencies))]
    rps = len(codes) / max(total_s, 1e-6)
    print(f"\n[health_load_smoke] n={len(codes)}, rps={rps:.1f}, p50_ms={p50:.2f}, p95_ms={p95:.2f}")


def test_concurrent_mocked_report_requests():
    main_mod._rate_limiter._hits.clear()
    main_mod._inflight_runs.clear()

    def fake_invoke(state, config=None):
        time.sleep(0.02)
        return {"ticker": state["ticker"], "question": state["question"], "final_report": "ok"}

    with patch("app.main.GRAPH.invoke", side_effect=fake_invoke), \
         patch("app.main.save_report"):
        with ThreadPoolExecutor(max_workers=4) as pool:
            resps = list(pool.map(
                lambda i: client.post("/report", json={"ticker": "AAPL", "question": f"Distinct question {i}"}),
                range(8),
            ))

    assert all(r.status_code == 200 for r in resps)
