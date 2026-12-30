from collections import defaultdict, deque
from contextlib import asynccontextmanager
import asyncio
import contextvars
import json
import logging
import os
import queue
import re
import threading
import time
from typing import Literal
import uuid

import openai
import requests
from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agents.graph import build_graph
from agents.judge_agent import detect_finetuned_capabilities
from agents.llm_client import LLM_BACKEND, LLM_MODEL
from app.schemas import ReportRequest
from data.retry import retry_with_backoff, sanitize_untrusted_text
from db.health import check_db_connection
from db.persistence import get_report_by_id, get_reports, save_report, report_payload
from retrieval.embedder import get_embedder, warm_up_embedder
from retrieval import vector_store
from data.edgar_fetcher import HEADERS as SEC_HEADERS
from langchain_core.tracers.langchain import LangChainTracer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_APP_START_TIME = time.monotonic()
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
MAX_REQUEST_BYTES = int(os.getenv("MAX_REQUEST_BYTES", "65536"))


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter per client IP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> tuple[bool, int]:
        if os.getenv("RATE_LIMIT_ENABLED", "true").lower() != "true":
            return True, 0
        limit = int(os.getenv("RATE_LIMIT_REQUESTS", "20"))
        window = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= window:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0


_rate_limiter = _SlidingWindowRateLimiter()
_inflight_lock = threading.Lock()
_inflight_runs: set[tuple] = set()


GRAPH = build_graph()
_company_directory_cache: list[dict] | None = None


def migrate_legacy_chroma_indexes():
    """Copy old per-ticker indexes into a legacy namespace for compatibility."""
    for collection in vector_store._client.list_collections():
        if not collection.name.startswith("ticker_") or len(collection.name.split("_")) != 2:
            continue
        legacy = vector_store._client.get_collection(collection.name)
        if legacy.count() == 0:
            continue
        ticker = collection.name.removeprefix("ticker_").upper()
        records = legacy.get(include=["documents", "embeddings", "metadatas"])
        chunks = [
            {"text": doc, "embedding": embedding,
             "section": (metadata or {}).get("section", "Item General")}
            for doc, embedding, metadata in zip(records["documents"], records["embeddings"], records["metadatas"])
        ]
        vector_store.ingest_filing(ticker, chunks, "legacy", {"filing_date": "unknown", "report_date": "unknown"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Warming up SentenceTransformer embedder on server startup...")
    warm_up_embedder()
    migrate_legacy_chroma_indexes()
    logger.info("Embedder warm-up and legacy Chroma migration complete.")
    yield


_DEFAULT_CORS_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]
_cors_env = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env else _DEFAULT_CORS_ORIGINS

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def request_context_and_limits(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = _request_id_var.set(req_id)
    start = time.perf_counter()
    try:
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > MAX_REQUEST_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
        if request.method in ("POST", "PUT", "PATCH"):
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_REQUEST_BYTES:
                    return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
                chunks.append(chunk)
            request._body = b"".join(chunks)
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        logger.info(
            "http_request request_id=%s method=%s path=%s status=%s duration_ms=%s",
            req_id, request.method, request.url.path, response.status_code, duration_ms,
        )
        return response
    finally:
        _request_id_var.reset(token)


def validate_ticker(ticker: str) -> str:
    cleaned = ticker.strip().upper() if ticker else ""
    if not cleaned or not re.fullmatch(r"[A-Z0-9.-]{1,15}", cleaned):
        raise HTTPException(
            status_code=400,
            detail="Invalid ticker symbol.",
        )
    return cleaned


def _get_company_directory() -> list[dict]:
    global _company_directory_cache
    if _company_directory_cache is None:
        def _fetch():
            resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=15)
            resp.raise_for_status()
            return resp

        response = retry_with_backoff(_fetch, max_attempts=3, base_delay=0.5)
        _company_directory_cache = [
            {"ticker": str(entry["ticker"]).upper(), "name": entry["title"], "cik": str(entry["cik_str"]).zfill(10)}
            for entry in response.json().values()
        ]
    return _company_directory_cache


@app.get("/companies/search")
def search_companies(q: str = Query(..., min_length=1, max_length=100)):
    query = q.casefold().strip()
    try:
        directory = _get_company_directory()
        rows = [row for row in directory if row["ticker"].casefold() == query]
        if not rows:
            rows = [row for row in directory if query in row["name"].casefold()]
        return rows[:10]
    except Exception as exc:
        logger.exception("SEC company search failed: %s", exc)
        raise HTTPException(status_code=502, detail="Company search is temporarily unavailable.") from exc


def build_ui_payload(state: dict) -> dict:
    return {
        "ticker": state.get("ticker"),
        "company_name": state.get("company_name"),
        "question": state.get("question"),
        "final_report": state.get("final_report"),
        "judge_score": state.get("judge_score"),
        "price_data": state.get("price_data"),
        "fundamentals": state.get("fundamentals"),
        "confidence_label": state.get("confidence_label"),
        "confidence_reasoning": state.get("confidence_reasoning"),
        "retry_count": state.get("retry_count", 0),
        "llm_backend": LLM_BACKEND,
        "llm_model": LLM_MODEL,
        "judge_mode": state.get("judge_mode", "api"),
        "requested_judge_mode": state.get("requested_judge_mode", state.get("judge_mode", "api")),
        "actual_judge_backend": state.get("actual_judge_backend", "unknown"),
        "actual_model": state.get("actual_model", "unknown"),
        "evaluation_status": state.get("evaluation_status", "unknown"),
        "inference_latency_ms": state.get("inference_latency_ms"),
        "fallback_reason": state.get("fallback_reason"),
        "evaluation_error": state.get("evaluation_error"),
        "search_mode": state.get("search_mode", "hybrid"),
        "retrieval_mode": state.get("retrieval_mode", "adaptive"),
        "retrieval_status": state.get("retrieval_status", "not_scored"),
        "filing_metadata": state.get("filing_metadata", {}),
        "market_data_as_of": state.get("market_data_as_of"),
        "data_warnings": state.get("data_warnings", []),
        "langsmith_tracing": state.get("langsmith_tracing", False),
        "langsmith_trace_url": state.get("langsmith_trace_url"),
        "request_id": _request_id_var.get(),
        "agent_latencies_ms": state.get("agent_latencies_ms", {}),
        "pipeline_latency_ms": state.get("pipeline_latency_ms"),
    }


def langsmith_api_key_configured() -> bool:
    return any(
        os.getenv(name, "").strip() and not os.getenv(name, "").strip().lower().startswith("your_")
        for name in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    )


def create_langsmith_tracer(enabled: bool) -> LangChainTracer | None:
    """Build a request-local tracer without changing process-wide tracing flags."""
    if not enabled:
        return None
    project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "fin-research-agent"
    return LangChainTracer(project_name=project)


def _validate_judge_request(judge_mode: str, allow_judge_fallback: bool) -> None:
    if judge_mode == "finetuned":
        cap = detect_finetuned_capabilities()
        if not cap["available"] and not allow_judge_fallback:
            raise HTTPException(status_code=422, detail=cap["reason"])


@app.get("/judge/capabilities")
def judge_capabilities():
    return {
        "api": {
            "available": True,
            "backend": LLM_BACKEND,
            "model": LLM_MODEL,
            "reason": None,
        },
        "finetuned": detect_finetuned_capabilities(),
    }


def _enforce_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = _rate_limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait before submitting another research request.",
            headers={"Retry-After": str(retry_after)},
        )


def _acquire_inflight_key(key: tuple) -> None:
    with _inflight_lock:
        if key in _inflight_runs:
            raise HTTPException(
                status_code=409,
                detail="An identical research report is already in progress.",
            )
        _inflight_runs.add(key)


def _release_inflight_key(key: tuple) -> None:
    with _inflight_lock:
        _inflight_runs.discard(key)


@app.post("/report")
def create_report(request: ReportRequest, http_request: Request):
    _enforce_rate_limit(http_request)
    if not request.ticker and not request.company_name:
        raise HTTPException(status_code=422, detail="Choose a company before running research.")
    if request.company_name:
        match = next((row for row in _get_company_directory() if row["name"].casefold() == request.company_name.casefold()), None)
        if not match:
            raise HTTPException(status_code=422, detail="Select a company from the search results.")
        ticker = validate_ticker(request.ticker or match["ticker"])
        if ticker != match["ticker"]:
            raise HTTPException(status_code=422, detail="Company name and ticker do not match.")
        company_name = match["name"]
    else:
        ticker = validate_ticker(request.ticker or "")
        company_name = ticker
    logger.info("Starting synchronous report generation for %s request_id=%s", ticker, _request_id_var.get())

    _validate_judge_request(request.judge_mode, request.allow_judge_fallback)
    cleaned_question = sanitize_untrusted_text(request.question, 500)
    if not cleaned_question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    inflight_key = (ticker, cleaned_question, request.judge_mode, request.search_mode, request.retrieval_mode)
    _acquire_inflight_key(inflight_key)

    try:
        if request.langsmith_tracing and not langsmith_api_key_configured():
            raise HTTPException(status_code=422, detail="LangSmith tracing is enabled, but no LangSmith API key is configured. Add LANGSMITH_API_KEY to .env and restart the app.")
        initial_state = {
            "ticker": ticker,
            "company_name": company_name,
            "question": cleaned_question,
            "current_query": cleaned_question,
            "judge_mode": request.judge_mode,
            "allow_judge_fallback": request.allow_judge_fallback,
            "search_mode": request.search_mode,
            "retrieval_mode": request.retrieval_mode,
            "langsmith_tracing": request.langsmith_tracing,
        }
        tracer = create_langsmith_tracer(request.langsmith_tracing)
        config = {"callbacks": [tracer]} if tracer else None
        t0 = time.perf_counter()
        result = GRAPH.invoke(initial_state, config=config) if config else GRAPH.invoke(initial_state)
        result["pipeline_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if tracer:
            try:
                result["langsmith_trace_url"] = tracer.get_run_url()
            except Exception:
                logger.debug("Could not create LangSmith trace URL", exc_info=True)
        save_report(result)
        logger.info("Report saved successfully for %s request_id=%s", ticker, _request_id_var.get())
        return build_ui_payload(result)

    except HTTPException:
        raise

    except openai.APITimeoutError as e:
        logger.exception("AI provider timeout generating report for %s: %s", ticker, e)
        raise HTTPException(
            status_code=504,
            detail="The AI research service timed out. Please try again.",
        ) from e

    except (openai.APIError, RuntimeError) as e:
        logger.exception("Pipeline upstream error generating report for %s: %s", ticker, e)
        raise HTTPException(
            status_code=502,
            detail="Upstream AI provider error occurred while generating report. Please try again.",
        ) from e

    except Exception as e:
        logger.exception("Unexpected error generating report for %s: %s", ticker, e)
        raise HTTPException(
            status_code=500,
            detail="An unexpected internal error occurred.",
        ) from e
    finally:
        _release_inflight_key(inflight_key)


@app.get("/report/stream")
async def report_stream(
    http_request: Request,
    ticker: str | None = None,
    company_name: str | None = None,
    question: str = Query(..., min_length=1, max_length=500),
    judge_mode: Literal["api", "finetuned"] = "api",
    allow_judge_fallback: bool = False,
    search_mode: Literal["dense", "bm25", "hybrid"] = "hybrid",
    retrieval_mode: Literal["fixed", "adaptive"] = "fixed",
    langsmith_tracing: bool = False,
):
    _enforce_rate_limit(http_request)
    if not ticker and not company_name:
        raise HTTPException(status_code=422, detail="Choose a company before running research.")
    if company_name:
        directory = await asyncio.to_thread(_get_company_directory)
        match = next((row for row in directory if row["name"].casefold() == company_name.casefold()), None)
        if not match:
            raise HTTPException(status_code=422, detail="Select a company from the search results.")
        validated_ticker = validate_ticker(ticker or match["ticker"])
        if validated_ticker != match["ticker"]:
            raise HTTPException(status_code=422, detail="Company name and ticker do not match.")
        resolved_company_name = match["name"]
    else:
        validated_ticker = validate_ticker(ticker or "")
        resolved_company_name = validated_ticker
    _validate_judge_request(judge_mode, allow_judge_fallback)

    cleaned_question = sanitize_untrusted_text(question, 500)
    if not cleaned_question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    inflight_key = (validated_ticker, cleaned_question, judge_mode, search_mode, retrieval_mode)
    _acquire_inflight_key(inflight_key)

    async def event_generator():
        cancel_event = threading.Event()
        worker_started = False
        try:
            logger.info("Starting streamed report generation for %s request_id=%s", validated_ticker, _request_id_var.get())
            yield f"event: stage\ndata: {json.dumps({'stage': 'data', 'message': 'Fetching SEC filing & market data...'})}\n\n"

            initial_state = {
                "ticker": validated_ticker,
                "company_name": resolved_company_name,
                "question": cleaned_question,
                "current_query": cleaned_question,
                "judge_mode": judge_mode,
                "allow_judge_fallback": allow_judge_fallback,
                "search_mode": search_mode,
                "retrieval_mode": retrieval_mode,
                "langsmith_tracing": langsmith_tracing,
            }

            if langsmith_tracing and not langsmith_api_key_configured():
                yield f"event: error\ndata: {json.dumps({'message': 'LangSmith tracing is on, but no LangSmith API key is configured. Add LANGSMITH_API_KEY to .env and restart the app.'})}\n\n"
                return
            final_state = dict(initial_state)
            tracer = create_langsmith_tracer(langsmith_tracing)
            config = {"callbacks": [tracer]} if tracer else None

            chunk_q: queue.Queue = queue.Queue()
            sentinel = object()

            def _run_stream():
                try:
                    stream = GRAPH.stream(initial_state, config=config) if config else GRAPH.stream(initial_state)
                    for chunk in stream:
                        if cancel_event.is_set():
                            break
                        chunk_q.put((time.perf_counter(), chunk))
                except Exception as exc:
                    chunk_q.put(exc)
                finally:
                    chunk_q.put(sentinel)
                    _release_inflight_key(inflight_key)

            worker = threading.Thread(target=_run_stream, daemon=True)
            worker.start()
            worker_started = True

            agent_latencies_ms: dict[str, float] = {}
            last_ts = time.perf_counter()
            pipeline_start = last_ts

            while True:
                if await http_request.is_disconnected():
                    cancel_event.set()
                    logger.info("SSE client disconnected for %s request_id=%s", validated_ticker, _request_id_var.get())
                    return
                try:
                    item = await asyncio.to_thread(chunk_q.get, timeout=0.05)
                except queue.Empty:
                    continue
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item

                now_ts, chunk = item
                stage_ms = round((now_ts - last_ts) * 1000, 2)
                last_ts = now_ts
                for node_name, node_output in chunk.items():
                    if isinstance(node_output, dict):
                        final_state.update(node_output)
                    agent_latencies_ms[node_name] = round(agent_latencies_ms.get(node_name, 0.0) + stage_ms, 2)
                    yield f"event: stage\ndata: {json.dumps({'stage': node_name, 'message': f'Completed {node_name}', 'stage_latency_ms': stage_ms})}\n\n"

            final_state["agent_latencies_ms"] = agent_latencies_ms
            final_state["pipeline_latency_ms"] = round((time.perf_counter() - pipeline_start) * 1000, 2)
            if tracer:
                try:
                    final_state["langsmith_trace_url"] = tracer.get_run_url()
                except Exception:
                    logger.debug("Could not create LangSmith trace URL", exc_info=True)

            save_report(final_state)
            logger.info("Streamed report saved to database for %s request_id=%s", validated_ticker, _request_id_var.get())

            ui_payload = build_ui_payload(final_state)
            yield f"event: complete\ndata: {json.dumps(ui_payload)}\n\n"

        except Exception as e:
            logger.exception("Streaming error occurred for %s: %s", validated_ticker, e)
            yield f"event: error\ndata: {json.dumps({'message': 'An error occurred while generating the research report. Please try again.'})}\n\n"
        finally:
            cancel_event.set()
            if not worker_started:
                _release_inflight_key(inflight_key)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/reports")
def list_reports(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    return [report_payload(report) for report in get_reports(limit=limit, offset=offset)]


@app.get("/reports/{report_id}")
def get_one_report(report_id: int = Path(..., ge=1)):
    report = get_report_by_id(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report_payload(report)


@app.get("/health")
def health_check():
    db_ok = check_db_connection()
    try:
        vector_store._client.list_collections()
        chroma_ok = True
    except Exception:
        chroma_ok = False
    embedder_loaded = get_embedder.cache_info().currsize > 0
    uptime_s = round(time.monotonic() - _APP_START_TIME, 2)

    if not db_ok:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "database": False,
                "chroma": chroma_ok,
                "embedder_loaded": embedder_loaded,
                "uptime_seconds": uptime_s,
            },
        )
    return {
        "status": "ok" if chroma_ok else "degraded",
        "database": db_ok,
        "chroma": chroma_ok,
        "embedder_loaded": embedder_loaded,
        "uptime_seconds": uptime_s,
    }


# Mount frontend static files for serving UI at "/"
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
