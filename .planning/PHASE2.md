# Phase 2 Plan: RAG and Retrieval Optimization

## 1. Baseline Findings
- **Chunk token overflow:** `all-MiniLM-L6-v2` has `max_seq_length = 256`, yet `ticker_aapl` (69 chunks) had `min_tok=5`, `max_tok=762`, `avg_tok=487.3`, with **51/69 (73.9%)** chunks exceeding 256 tokens.
- **Section splitting:** `split_into_sections` missed case/punctuation variants and emitted tiny TOC stub chunks (`min_tok=5`).
- **Benchmark (`eval/section_retrieval_benchmark.py`, 24 queries across 6 tickers):**
  - `dense`: `section_recall_at_5=0.417`, `mrr=0.396`, `avg_ms=101.35`
  - `bm25`: `section_recall_at_5=0.333`, `mrr=0.264`, `avg_ms=88.24`
  - `hybrid`: `section_recall_at_5=0.417`, `mrr=0.344`, `avg_ms=98.92`
- **Wasted work:** `_fetch()` always ran both dense embedding+query AND full-collection BM25 regardless of `search_mode`, and `bm25_scores()` recomputed `df` inside the per-document loop ($O(D^2 \cdot Q)$).
- **SEC download coupling:** `get_latest_10k_record()` always downloaded the full 10-K HTML before checking if the accession was already indexed in Chroma.
- **Adaptive retrieval drift:** `confidence_scorer_node` evaluated against `current_query` on retries instead of the original `question`, and `retriever_agent_node` overwrote previous chunks instead of preserving useful evidence.

## 2. Implementation Scope
- `retrieval/embedder.py`: export `EMBEDDING_MODEL_NAME`, `EMBEDDING_MAX_TOKENS=256`, offline fallback (`local_files_only=True`), and `count_tokens()`.
- `retrieval/chunker.py`: tokenizer-aware section-preserving chunker (`max_tokens=220`, `overlap_tokens=32`), improved SEC Item/Part heading detection + TOC filtering, table-row boundary preservation, and chunk metadata (`chunk_index`, `token_count`, `contains_table`, `chunk_config`).
- `retrieval/vector_store.py`: versioned collection naming `(ticker, filing_id, embedding_model, chunk_config)` while preserving legacy collections; only execute the requested `search_mode`; optional lightweight reranking hook.
- `retrieval/bm25.py`: precompute `df` once per unique query term.
- `data/edgar_fetcher.py` & `agents/data_agent.py`: separate `get_latest_10k_metadata(cik)` from `download_filing_html(url)`; skip HTML download & re-ingestion when the versioned Chroma collection already exists; avoid presenting stale filings as current.
- `retrieval/confidence_scorer.py`, `agents/retriever_agent.py`, `agents/graph.py`, `agents/report_agent.py`: evaluate against original `question`, track `previous_queries`, merge/deduplicate chunks across retries, and surface explicit `retrieval_status="insufficient"` after bounded retries.
- `eval/section_retrieval_benchmark.py` & `tests/`: benchmark before/after + optional reranker comparison, and comprehensive offline tests.

## 3. Completion Status & Benchmark Summary
- `dense` avg latency: `101.35 ms -> 47.85 ms` (-52.8%), `bm25` avg latency: `88.24 ms -> 47.56 ms` (-46.1%), `hybrid` avg latency: `98.92 ms -> 78.19 ms` (-21.0%).
- `BAAI/bge-reranker-base` on CPU exceeded 15s/query; kept opt-in (`rerank=False` by default).
- CodeRabbit review completed (11 findings triaged, 6 valid fixes applied).
- Full offline pytest suite verified after final edits.
