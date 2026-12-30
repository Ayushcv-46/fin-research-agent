from unittest.mock import patch
from fastapi.testclient import TestClient

from agents.llm_client import LLM_BACKEND, LLM_MODEL
from app.main import app

client = TestClient(app)


def test_report_endpoint_excludes_filing_text():
    """Verify that /report returns allowlist fields and does not include filing_text."""
    mock_final_state = {
        "ticker": "AAPL",
        "question": "What is the outlook?",
        "filing_text": "RAW SECRET FILING TEXT THAT SHOULD NEVER BE EXPOSED",
        "final_report": "Report content here",
        "judge_score": {"overall": 10},
        "price_data": {"price": 150.0},
        "fundamentals": {"pe_ratio": 20},
        "confidence_label": "Correct",
        "confidence_reasoning": "Reasoning here",
        "retry_count": 0,
    }

    with patch("app.main.GRAPH.invoke", return_value=mock_final_state), \
         patch("app.main.save_report"):
        response = client.post("/report", json={
            "ticker": "AAPL",
            "question": "What is the outlook?",
            "judge_mode": "api",
            "search_mode": "hybrid",
            "retrieval_mode": "fixed",
        })

    assert response.status_code == 200
    data = response.json()
    assert "filing_text" not in data
    assert data["ticker"] == "AAPL"
    assert data["question"] == "What is the outlook?"
    assert data["final_report"] == "Report content here"
    assert data["judge_score"] == {"overall": 10}
    assert data["retry_count"] == 0
    assert data["search_mode"] == "hybrid"
    assert data["llm_backend"] == LLM_BACKEND
    assert data["llm_model"] == LLM_MODEL


def test_invalid_judge_mode_returns_422_post():
    """Verify that passing an invalid judge_mode to /report returns 422 Unprocessable Entity."""
    response = client.post("/report", json={
        "ticker": "AAPL",
        "question": "What is the outlook?",
        "judge_mode": "invalid_mode",
    })
    assert response.status_code == 422


def test_invalid_judge_mode_returns_422_stream():
    """Verify that passing an invalid judge_mode to /report/stream returns 422 Unprocessable Entity."""
    response = client.get("/report/stream?ticker=AAPL&question=What+is+outlook&judge_mode=invalid_mode")
    assert response.status_code == 422


def test_finetuned_judge_reports_missing_optional_runtime():
    cap = {"available": False, "backend": None, "model": "finetune/full_adapter_v1", "base_model": None, "reason": "No NVIDIA CUDA GPU detected."}
    with patch("app.main.detect_finetuned_capabilities", return_value=cap):
        post_resp = client.post("/report", json={"ticker": "AAPL", "question": "outlook", "judge_mode": "finetuned"})
        stream_resp = client.get("/report/stream?ticker=AAPL&question=outlook&judge_mode=finetuned")
    assert post_resp.status_code == 422
    assert stream_resp.status_code == 422
    assert "CUDA" in post_resp.json()["detail"]
    assert "CUDA" in stream_resp.json()["detail"]


def test_judge_capabilities_endpoint():
    cap = {"available": False, "backend": None, "model": "finetune/full_adapter_v1", "base_model": None, "reason": "No CUDA"}
    with patch("app.main.detect_finetuned_capabilities", return_value=cap):
        resp = client.get("/judge/capabilities")
    assert resp.status_code == 200
    data = resp.json()
    assert data["api"]["available"] is True
    assert data["api"]["backend"] == LLM_BACKEND
    assert data["api"]["model"] == LLM_MODEL
    assert data["finetuned"]["available"] is False


def test_finetuned_mode_sync_and_stream_consistent_when_available():
    cap = {"available": True, "backend": "finetuned_remote", "model": "qwen-judge", "base_model": None, "reason": None}
    node_output = {
        "final_report": "Final report",
        "judge_score": {"grounding": 8, "completeness": 8, "clarity": 8, "overall": 8, "flagged_issues": []},
        "requested_judge_mode": "finetuned",
        "actual_judge_backend": "finetuned_remote",
        "actual_model": "qwen-judge",
        "evaluation_status": "success",
        "inference_latency_ms": 120.5,
        "fallback_reason": None,
        "evaluation_error": None,
    }
    with patch("app.main.detect_finetuned_capabilities", return_value=cap), \
         patch("app.main.GRAPH.invoke", return_value={"ticker": "AAPL", "question": "outlook", "judge_mode": "finetuned", **node_output}), \
         patch("app.main.GRAPH.stream", return_value=[{"judge": node_output}]), \
         patch("app.main.save_report"):
        post_resp = client.post("/report", json={"ticker": "AAPL", "question": "outlook", "judge_mode": "finetuned"})
        stream_resp = client.get("/report/stream?ticker=AAPL&question=outlook&judge_mode=finetuned")

    assert post_resp.status_code == 200
    assert stream_resp.status_code == 200
    post_data = post_resp.json()
    assert post_data["actual_judge_backend"] == "finetuned_remote"
    assert post_data["evaluation_status"] == "success"
    assert '"actual_judge_backend": "finetuned_remote"' in stream_resp.text


def test_frontend_exposes_judge_mode_selector():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        html = f.read()
    with open("frontend/app.js", "r", encoding="utf-8") as f:
        js = f.read()
    assert 'id="judge-mode"' in html
    assert 'id="allow-judge-fallback"' in html
    assert 'judge_mode: "api"' not in js


def test_empty_question_returns_422():
    """Verify that an empty question fails min_length validation with 422."""
    response = client.post("/report", json={
        "ticker": "AAPL",
        "question": "",
        "judge_mode": "api",
    })
    assert response.status_code == 422


def test_invalid_search_mode_returns_422():
    response = client.post("/report", json={"ticker": "AAPL", "question": "outlook", "search_mode": "unknown"})
    assert response.status_code == 422


def test_company_name_must_be_selected_from_directory():
    with patch("app.main._get_company_directory", return_value=[{"ticker": "DIS", "name": "The Walt Disney Company", "cik": "0001744489"}]):
        response = client.post("/report", json={"company_name": "Disney Corporation", "question": "What does this company do?"})
    assert response.status_code == 422


def test_company_search_prefers_exact_ticker():
    companies = [
        {"ticker": "A", "name": "A Example Holdings"},
        {"ticker": "AA", "name": "AA Example Inc"},
    ]
    with patch("app.main._get_company_directory", return_value=companies):
        response = client.get("/companies/search?q=AA")
    assert response.status_code == 200
    assert response.json()[0]["ticker"] == "AA"


def test_ticker_validation_accepts_sec_class_share_tickers():
    from app.main import validate_ticker
    assert validate_ticker("brk.b") == "BRK.B"
