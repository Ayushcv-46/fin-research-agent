# Phase 3 Plan: Reliability and Security

## 1. Threat Model & Confirmed Issues
1. **Stored/Reflected XSS via Filing HTML:** `agents/report_agent.py` interpolates raw `chunk['section']` and `chunk['text']` into HTML `<li>` tags, and `frontend/app.js` renders `marked.parse(report)` directly into `innerHTML` without sanitization.
2. **Prompt Injection:** User `question` and untrusted 10-K `chunks` are interpolated directly into prompts without control-char sanitization or untrusted-data delimiters.
3. **Unvalidated Citations & Market vs. Filing Confusion:** `analyst_agent.py` does not verify `draft.citations` against `retrieved_chunks` sections; `judge_prompt.py` does not receive market data, risking false ungrounded penalties.
4. **Concurrency Races:** `data/cache.py` writes `cache_store.json` non-atomically without a lock; `retrieval/vector_store.py` `ingest_filing` has a check-then-act race allowing duplicate concurrent ingestion.
5. **No Transient Retries:** `data/edgar_fetcher.py`, `data/market_data.py`, and `app/main.py` `_get_company_directory` fail immediately on transient 429/5xx/timeouts.
6. **ChromaDB Outage Crash:** `agents/retriever_agent.py` does not catch ChromaDB exceptions for graceful degradation.
7. **Insecure CORS & Missing Security Headers:** `app/main.py` sets `allow_origins=["*"]` with `allow_credentials=True`.

## 2. Implementation Scope
- `data/retry.py`: bounded exponential-backoff retry helper + `sanitize_untrusted_text()`.
- `data/cache.py`: `threading.RLock()` + atomic temp-file `os.replace()` writes.
- `data/edgar_fetcher.py`, `data/market_data.py`: bounded retries on transient HTTP/network errors.
- `retrieval/vector_store.py`: per-collection `threading.Lock` around `ingest_filing` to prevent duplicate concurrent ingestion.
- `agents/prompts/analyst_prompt.py`, `agents/prompts/judge_prompt.py`, `retrieval/confidence_scorer.py`, `agents/retriever_agent.py`: untrusted-data delimiters + sanitization, filing vs. market data separation, Judge market-data visibility.
- `agents/analyst_agent.py`, `agents/retriever_agent.py`, `agents/report_agent.py`: citation validation against retrieved sections, ChromaDB graceful degradation, HTML escaping in `report_agent.py`.
- `frontend/app.js`: client-side `sanitizeHtml()` on `marked.parse()` output with `URL` protocol allowlist.

## 3. Completion Status
- Complete offline regression suite passed after final edits.
- CodeRabbit review completed (17 findings triaged, 4 valid Phase 3 fixes applied).
