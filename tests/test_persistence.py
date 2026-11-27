from unittest.mock import patch, MagicMock
from db.models import Report
from db.persistence import save_report, report_payload


def test_save_report_with_none_judge_score():
    mock_session = MagicMock()
    with patch("db.persistence.SessionLocal", return_value=mock_session):
        state = {
            "ticker": "AAPL",
            "company_name": "Apple Inc.",
            "question": "How is AAPL doing?",
            "final_report": "Report text",
            "judge_score": None,
            "retrieval_mode": "adaptive",
            "judge_mode": "api",
        }
        report = save_report(state)

        assert report.ticker == "AAPL"
        assert report.company_name == "Apple Inc."
        assert report.overall == -1
        assert report.grounding == -1
        assert mock_session.add.called
        assert mock_session.commit.called
        assert mock_session.close.called


def test_save_report_preserves_zero_score_and_metadata():
    mock_session = MagicMock()
    with patch("db.persistence.SessionLocal", return_value=mock_session):
        state = {
            "ticker": "MSFT",
            "question": "Risks?",
            "final_report": "Report",
            "judge_score": {"grounding": 0, "completeness": 5, "clarity": 6, "overall": 4},
            "judge_mode": "finetuned",
            "requested_judge_mode": "finetuned",
            "actual_judge_backend": "finetuned_remote",
            "actual_model": "qwen-judge",
            "evaluation_status": "success",
            "inference_latency_ms": 210.0,
            "fallback_reason": None,
        }
        report = save_report(state)

    assert report.grounding == 0
    assert report.requested_judge_mode == "finetuned"
    assert report.actual_judge_backend == "finetuned_remote"
    assert report.actual_model == "qwen-judge"
    assert report.evaluation_status == "success"
    assert report.inference_latency_ms == 210.0


def test_historical_report_without_metadata_marks_unknown():
    legacy = Report(
        id=1,
        ticker="AAPL",
        question="Old question",
        final_report="Old report",
        grounding=8.0,
        completeness=8.0,
        clarity=8.0,
        overall=8.0,
        judge_mode="finetuned",
    )
    payload = report_payload(legacy)
    assert payload["actual_judge_backend"] == "unknown"
    assert payload["actual_model"] == "unknown"
    assert payload["evaluation_status"] == "unknown"
    assert payload["requested_judge_mode"] == "finetuned"
