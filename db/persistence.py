# Database persistence layer
import json
from db.session import SessionLocal, get_db_session
from db.models import Report

def save_report(graph_state: dict) -> Report:
    judge_score = graph_state.get("judge_score") or {}
    requested_mode = graph_state.get("requested_judge_mode") or graph_state.get("judge_mode")
    flagged = judge_score.get("flagged_issues")
    flagged_json = json.dumps(flagged) if isinstance(flagged, list) else None

    report = Report(
        ticker=graph_state.get("ticker"),
        company_name=graph_state.get("company_name"),
        question=graph_state.get("question"),
        final_report=graph_state.get("final_report"),
        grounding=judge_score["grounding"] if "grounding" in judge_score else -1,
        completeness=judge_score["completeness"] if "completeness" in judge_score else -1,
        clarity=judge_score["clarity"] if "clarity" in judge_score else -1,
        overall=judge_score["overall"] if "overall" in judge_score else -1,
        retrieval_mode=graph_state.get("retrieval_mode"),
        judge_mode=graph_state.get("judge_mode"),
        requested_judge_mode=requested_mode,
        actual_judge_backend=graph_state.get("actual_judge_backend"),
        actual_model=graph_state.get("actual_model"),
        evaluation_status=graph_state.get("evaluation_status"),
        inference_latency_ms=graph_state.get("inference_latency_ms"),
        fallback_reason=graph_state.get("fallback_reason"),
        evaluation_error=graph_state.get("evaluation_error"),
        flagged_issues=flagged_json,
    )

    session = SessionLocal()
    try:
        session.add(report)
        session.commit()
        session.refresh(report)
        return report
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_reports(limit: int = 20, offset: int = 0) -> list[Report]:
    with get_db_session() as session:
        return (
            session.query(Report)
            .order_by(Report.timestamp.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )


def get_report_by_id(report_id: int) -> Report | None:
    with get_db_session() as session:
        return session.query(Report).filter(Report.id == report_id).first()


def report_payload(report: Report) -> dict:
    """Return stable fields used by history/details responses."""
    actual_backend = getattr(report, "actual_judge_backend", None) or "unknown"
    actual_model = getattr(report, "actual_model", None)
    eval_status = getattr(report, "evaluation_status", None) or "unknown"
    requested_mode = getattr(report, "requested_judge_mode", None) or getattr(report, "judge_mode", None) or "unknown"
    if actual_backend == "unknown" and actual_model is None:
        actual_model = "unknown"

    raw_flagged = getattr(report, "flagged_issues", None)
    try:
        parsed_flagged = json.loads(raw_flagged) if raw_flagged is not None else None
    except json.JSONDecodeError:
        parsed_flagged = None

    has_scores = (
        report.overall is not None
        and report.overall >= 0
        and eval_status in ("success", "unknown")
    )
    judge_score = (
        {
            "grounding": report.grounding,
            "completeness": report.completeness,
            "clarity": report.clarity,
            "overall": report.overall,
            "flagged_issues": parsed_flagged,
        }
        if has_scores
        else None
    )

    return {
        "id": report.id,
        "ticker": report.ticker,
        "company_name": getattr(report, "company_name", None),
        "question": report.question,
        "timestamp": report.timestamp,
        "final_report": report.final_report,
        "grounding": report.grounding,
        "completeness": report.completeness,
        "clarity": report.clarity,
        "overall": report.overall,
        "judge_score": judge_score,
        "judge_mode": getattr(report, "judge_mode", None) or "unknown",
        "requested_judge_mode": requested_mode,
        "actual_judge_backend": actual_backend,
        "actual_model": actual_model,
        "evaluation_status": eval_status,
        "inference_latency_ms": getattr(report, "inference_latency_ms", None),
        "fallback_reason": getattr(report, "fallback_reason", None),
        "evaluation_error": getattr(report, "evaluation_error", None),
    }
