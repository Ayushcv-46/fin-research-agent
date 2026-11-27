# Phase 4 Plan: Backend Engineering and System Design

## 1. Architecture & Bottleneck Audit
- **Modular Monolith:** Keep FastAPI + LangGraph + SQLite + ChromaDB in a single deployable service; no Redis/Celery/Postgres/K8s needed at current single-node scale.
- **SQLite Concurrency:** Default rollback journal causes `database is locked` under concurrent reads/writes; enable `WAL` mode, `busy_timeout=5000`, and `get_db_session()` with `rollback()` + `close()`.
- **API Protections:** Missing request-size limit (413), missing rate limiting (429), missing duplicate in-flight run guard (409), and no pagination on `/reports`.
- **Observability:** No `X-Request-ID`, no structured request logs, no per-agent latency metrics, and `/health` only checked `SELECT 1`.
- **SSE:** `report_stream` was synchronous and did not check client disconnects.
- **Background Jobs Evaluation:** FastAPI threadpool + SSE streaming handles interactive reports without external queues; `BackgroundTasks` can be used if async pre-ingestion is added later, avoiding Celery/Redis operational overhead.

## 2. Implementation Scope
- `db/session.py`, `db/health.py`, `db/persistence.py`: SQLite WAL + `busy_timeout`, `get_db_session()` context manager with rollback, paginated `get_reports(limit, offset)`.
- `app/main.py`: `X-Request-ID` & structured logging middleware, 64 KB request-size limit (413), sliding-window IP rate limiter (429), in-flight duplicate run guard (409), async SSE with disconnect check + per-agent latency metrics, enriched `/health`, and `/reports` pagination.
- `Dockerfile`, `docker-compose.yml`: non-root user, `HEALTHCHECK`, Uvicorn concurrency limit, and container resource limits.
- `tests/test_backend_and_load.py`: unit + concurrent load tests measuring throughput, latency, and error rate.

## 3. Completion Status & Measured Load Results
- Concurrent load smoke (`ThreadPoolExecutor(max_workers=8)`, `n=24` `/health` requests): `115.9 req/s`, `p50=63.19 ms`, `p95=83.40 ms`, 0% errors.
- CodeRabbit review completed (15 findings triaged, 8 valid fixes applied).
- Full offline regression suite verified after final edits.
