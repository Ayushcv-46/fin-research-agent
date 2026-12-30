# Financial Research Analyst

<div align="center">

**An educational financial research application that investigates a company's latest SEC 10-K alongside market data.**

[Architecture](#architecture) · [API](#api) · [Setup](#local-setup) · [Benchmarks](#benchmarks) · [Limitations](#limitations)

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)

</div>

## Overview

Long SEC annual filings (10-K) are difficult to search manually. This app maps a U.S. company name or ticker to its latest SEC 10-K, retrieves relevant passages via hybrid RAG, pairs them with `yfinance` market data, and streams a plain-language, citation-checked report over SSE.

> Educational project only — not financial advice. Groundedness means evaluated against retrieved chunks, not complete filing coverage.

## Key Engineering Highlights

- **Fine-tuned Judge & Transparency:** Runtime capability detection (`GET /judge/capabilities`) for remote GPU (`/v1/completions`), local CUDA/Unsloth, or opt-in CPU PEFT; Alpaca prompt/token-slice alignment; Pydantic validation without fabricated default scores; explicit `allow_judge_fallback` disclosure and SQLite metadata tracking.
- **Tokenizer-Aware Hybrid RAG:** `220`-token section- and table-preserving chunks (`32`-token overlap) respecting MiniLM's `256`-token limit; TOC stub filtering; accession- and config-versioned ChromaDB indexes; metadata-first SEC checks skipping redundant HTML downloads; isolated `dense`, `bm25`, and `hybrid` (RRF) paths; original-question confidence scoring with cross-retry chunk merging.
- **Reliability & Security:** Inline and list citation verification; `<untrusted_*>` prompt-injection framing; HTML-escaped sources + DOM-based `sanitizeHtml()`; atomic `os.replace` caching; per-collection ingestion locks; bounded exponential-backoff retries; scoped CORS and security headers.
- **Backend & Ops:** SQLite WAL mode + `busy_timeout=5000`; `X-Request-ID` tracing; 64 KB body limit (`413`); per-IP sliding-window rate limiting (`429`); in-flight deduplication (`409`); `/reports` pagination; async SSE with disconnect cancellation and per-agent latency metrics; non-root Docker image with `HEALTHCHECK`.

## Architecture

```mermaid
flowchart LR
    U[Browser UI + DOM Sanitizer] -->|POST /report or SSE /report/stream| M[FastAPI: RequestID, 64KB Limit, Rate Limit, In-Flight Guard]
    M --> G[LangGraph StateGraph]
    G --> D[Data Agent: Metadata-First SEC + yfinance + Atomic Cache]
    D --> R[Retriever Agent: 220-tok Chunker + Versioned Chroma + BM25/RRF]
    R --> C[Confidence Scorer: Original-Question Check]
    C -->|adaptive retry < 2| R
    C -->|fixed / sufficient / max retries| A[Analyst Agent: Citation Validation + Framing]
    A --> J[Judge Agent: API / Remote GPU / CUDA / Opt-in CPU]
    J --> P[Report Agent: HTML-Escaped Sources]
    P --> DB[(SQLite WAL + Eval Metadata)]
```

### The Five Agents

| Agent | Role |
|---|---|
| **Data** | Fetches SEC 10-K metadata first (skips HTML download if versioned Chroma index exists) and `yfinance` snapshot (24h atomic cache). |
| **Retriever** | Chunks (220 tokens, section/table-aware), embeds (`all-MiniLM-L6-v2`), and queries ChromaDB via `dense`, `bm25`, or `hybrid` RRF. |
| **Analyst** | Generates structured `overview`, `bull_points`, `bear_points`, `summary`, and `citations` validated against retrieved sections. |
| **Judge** | Scores grounding, completeness, clarity, and overall (0–10) using the configured API backend or fine-tuned Qwen2.5-3B LoRA; discloses backend and latency. |
| **Report** | Renders Markdown report with market snapshot, HTML-escaped evidence excerpts, and insufficient-evidence warnings when applicable. |

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/report` | Synchronous report generation; enforces rate limit (`429`), 64 KB body limit (`413`), and in-flight deduplication (`409`). |
| `GET` | `/report/stream` | Async SSE stream emitting `stage` (`stage_latency_ms`), `complete` (`agent_latencies_ms`), or `error`; stops saving on disconnect. |
| `GET` | `/reports` | Paginated report history (`limit=1..100`, `offset>=0`), newest first. |
| `GET` | `/reports/{report_id}` | Single report (`report_id >= 1`) with persisted evaluation metadata (`unknown` for legacy rows). |
| `GET` | `/judge/capabilities` | Runtime availability for `api` and `finetuned` Judge backends. |
| `GET` | `/companies/search?q=...` | SEC company name and ticker autocomplete. |
| `GET` | `/health` | SQLite, ChromaDB, embedder cache status, and uptime (`200` ok/degraded, `503` on DB failure). |

## Local Setup

```bash
git clone https://github.com/Ayushcv-46/fin-research-agent.git
cd fin-research-agent
python -m venv .venv
# PowerShell: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env   # Set GEMINI_API_KEY for the default direct Gemini backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000/**.

### Docker Compose

```bash
docker compose up --build -d
curl http://localhost:8000/health
```

### Key Configuration (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `LLM_BACKEND` | Shared chat backend for the Analyst, query reformulation, API Judge and RAGAS. | `gemini` |
| `GEMINI_API_KEY` | Required for direct Gemini. | Unset |
| `GEMINI_MODEL` | Direct Gemini model ID. | `gemini-3.5-flash-lite` |
| `MODELMUX_API_KEY` | Dedicated tenant key, required for `LLM_BACKEND=modelmux`. | Unset |
| `MODELMUX_BASE_URL` | Host-run gateway API base URL ending in `/v1`. | `http://localhost:8080/v1` |
| `MODELMUX_MODEL` | Model ID configured in the gateway, required for `LLM_BACKEND=modelmux`. | Unset |
| `MODELMUX_DOCKER_BASE_URL` | Optional Compose-only gateway URL override. | `http://host.docker.internal:8080/v1` |
| `JUDGE_MODE` | Default Judge (`api` or `finetuned`). | `api` |
| `FINETUNED_INFERENCE_URL` | Optional remote OpenAI-compatible `/v1/completions` GPU endpoint. | Unset |
| `FINETUNED_ALLOW_CPU` / `FINETUNED_BASE_MODEL` | Opt-in CPU PEFT with non-4bit base model (`Qwen/Qwen2.5-3B-Instruct`). | `false` |
| `CORS_ALLOWED_ORIGINS` | Comma-separated allowed browser origins. | `localhost:8000,5500` |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | Per-IP rate limit on `/report` and `/report/stream`. | `20` / `60` |
| `MAX_REQUEST_BYTES` | Maximum POST/PUT/PATCH body size in bytes. | `65536` |
| `HF_HUB_OFFLINE` | Set `1` to skip HuggingFace hub checks when models are cached locally. | Unset |

### ModelMux gateway setup on Windows

Use a ModelMux checkout that includes `POST /v1/chat/completions`. In the ModelMux folder, configure that application's own `.env` with `CONFIG_PATH=config.yaml` and credentials for the upstream model you want to use. The default Mock configuration is useful for a connectivity check. Use a configured real provider for research.

```powershell
Set-Location C:/Users/ayushcv/Desktop/modelmux
docker compose up -d --build
docker compose exec app python scripts/create_api_key.py --name fin-research-agent --tenant fin-research-agent --rate-limit 60
```

Copy the generated key into the **agent's** `.env`. Leave your upstream provider keys in ModelMux when running in gateway mode. Keep both `.env` files out of Git.

```dotenv
LLM_BACKEND=modelmux
MODELMUX_API_KEY=<your dedicated ModelMux tenant key>
MODELMUX_BASE_URL=http://localhost:8080/v1
MODELMUX_MODEL=gemini-3.5-flash-lite
```

Launch the agent from its own folder using the local Uvicorn command above, or run `docker compose up -d --build` for the agent's Docker stack. On Docker Desktop for Windows, the agent Compose file defaults to `http://host.docker.internal:8080/v1` to reach the separately published ModelMux port. Set `MODELMUX_DOCKER_BASE_URL` in the agent's `.env` if Compose needs a different URL. Restart local processes or recreate containers after changing backend settings.

`ChatOpenAI` sends plain text through Chat Completions with streaming and the Responses API disabled. The agent still streams its own progress events to the browser. Gateway calls omit `top_p`, allow 45 seconds per request for the standard 30-second upstream budget, and give ModelMux sole control of network retries. A JSON repair prompt remains a separate model call when content fails validation. RAGAS requests multiple samples as separate single-choice calls, with one transport attempt per generation batch.

New report responses identify the configured `llm_backend` and `llm_model`. API Judge records identify the selected backend and configured model, and fine-tuned Judge records retain their own metadata. RAGAS scores carry the configured chat backend and model. The retrieval experiment saves each backend and model to its own results file.

```powershell
Set-Location C:/Users/ayushcv/Desktop/fin-research-agent
Invoke-RestMethod http://localhost:8000/judge/capabilities
python -m pytest -m live -q tests/e2e_test_run.py::test_e2e_pipeline_single_ticker
# Or test the running agent container
$body = @{ticker="AAPL"; question="What risks to growth does Apple discuss in its 10-K?"; judge_mode="api"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/report -ContentType "application/json" -Body $body
```

The live test requires SEC filing access, a Hugging Face embedding model available locally or for download, and a working real LLM. `mock-1` returns canned text and cannot produce the Analyst and Judge JSON needed for a financial report.

## Benchmarks

- **Multi-filing retrieval (`eval/multi_filing_eval.py`, 3 full-length 10-Ks: `AAPL`, `MSFT`, `NVDA` — 768 tokenizer-bounded chunks, max `223` tokens, 12 queries, `top_k=5`):**
  - `dense`: Recall@5 **0.667**, MRR **0.625**, avg **27.44 ms**
  - `bm25`: Recall@5 **0.667**, MRR **0.493**, avg **37.61 ms**
  - `hybrid` (RRF): Recall@5 **0.750**, MRR **0.694**, avg **62.75 ms**
- **Legacy 24-query latency speedup (`eval/section_retrieval_benchmark.py`):** `dense` **101.35 → 47.85 ms** (-52.8%), `bm25` **88.24 → 47.56 ms** (-46.1%), `hybrid` **98.92 → 78.19 ms** (-21.0%).
- **Phase 5 smoke check (`eval/phase5_eval.py`, 4 chunks, 12 queries):** cold chunk+embed+ingest **220.87 ms**, warm hybrid **25.02 ms** (smoke check only; `4 <= top_k=5`).
- **Health endpoint concurrency (`TestClient`, 8 threads, 24 `/health` requests):** **115.9 req/s**, `p50=63.19 ms`, `p95=83.40 ms`, 0% errors *(health endpoint only, not full LLM pipeline throughput)*.
- **Historical Colab T4 Judge agreement (`results/judge_agreement.json`, `n=12`):** `r=0.398` (`p=0.201`), 83.3% within ±2 pts, 100% both flagged, avg latency `11.81 s` (fine-tuned) vs. `7.82 s` (API).

## Tests

```bash
python -m pytest -q                # Offline unit and integration tests
python -m pytest -m live -q         # Opt-in live SEC/Gemini/remote-Judge tests
```

## Limitations

- **U.S. SEC 10-Ks only:** Foreign-exchange-only companies are not supported.
- **Fine-tuned Judge hardware:** Local 4-bit QLoRA (`unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit`) requires NVIDIA CUDA; CPU-only machines should use Gemini API or `FINETUNED_INFERENCE_URL`.
- **Single-worker state & no auth:** Rate limiting and in-flight deduplication are in-memory per worker; `/reports` has no user authentication.
- **SSE cancellation granularity:** Disconnect stops subsequent graph nodes and skips saving, but does not abort an active blocking HTTP call mid-node.
- **Prompt injection:** Delimiters and sanitization reduce risk but cannot guarantee 100% immunity against adversarial filing text.

## Responsible Use

Educational and engineering demonstration only. Independently verify all financial figures and SEC citations before making any decision.
