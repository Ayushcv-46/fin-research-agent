"""Multi-filing retrieval evaluation using full-length 10-K texts re-chunked with Phase 2 chunker."""
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import tempfile
import time

import chromadb

from eval.section_retrieval_benchmark import CASES, MODES, _metrics
from retrieval import vector_store
from retrieval.chunker import chunk_filing
from retrieval.embedder import get_embedder


def run(output_path: Path = Path("results/multi_filing_retrieval_eval.json")) -> dict:
    get_embedder()
    orig_client = vector_store._client

    # Extract stored filing documents from existing local Chroma collections (read-only).
    eval_cases = [c for c in CASES if c[0] in {"AAPL", "MSFT", "NVDA"}]
    tickers = sorted({t for t, _, _ in eval_cases})
    raw_filings: dict[str, str] = {}
    for ticker in tickers:
        col = orig_client.get_collection(f"ticker_{ticker.lower()}")
        records = col.get(include=["documents", "metadatas"])
        parts = []
        last_sec = None
        for doc, meta in zip(records["documents"], records["metadatas"]):
            sec = (meta or {}).get("section", "Item General")
            if sec != last_sec and sec != "Item General":
                parts.append(f"\n{sec}\n")
                last_sec = sec
            parts.append(doc)
        raw_filings[ticker] = "\n".join(parts)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        vector_store._client = chromadb.PersistentClient(path=tmp_dir)
        try:
            chunk_counts: dict[str, int] = {}
            max_tokens_seen = 0
            for ticker, text in raw_filings.items():
                filing_id = f"eval-{ticker}-v2"
                chunks = chunk_filing(text)
                chunk_counts[ticker] = len(chunks)
                if chunks:
                    max_tokens_seen = max(max_tokens_seen, max(c["token_count"] for c in chunks))
                vector_store.ingest_filing(ticker, chunks, filing_id, {"accession_number": filing_id})

            summary = {}
            for mode in MODES:
                rows = []
                latencies = []
                for ticker, question, expected in eval_cases:
                    filing_id = f"eval-{ticker}-v2"
                    t0 = time.perf_counter()
                    res = vector_store.query_filing(
                        ticker, question, top_k=5, search_mode=mode, filing_id=filing_id
                    )
                    latencies.append((time.perf_counter() - t0) * 1000)
                    rows.append({"expected_sections": expected, "results": res})
                m = _metrics(rows)
                m["avg_ms"] = round(statistics.mean(latencies), 2)
                m["p95_ms"] = round(sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2)
                summary[mode] = m
        finally:
            vector_store._client = orig_client

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": "Multi-filing retrieval evaluation over 3 full-length 10-K filings (AAPL, MSFT, NVDA) re-chunked with Phase 2 tokenizer-aware chunker (top_k=5).",
        "total_indexed_chunks": sum(chunk_counts.values()),
        "chunks_per_ticker": chunk_counts,
        "max_chunk_tokens": max_tokens_seen,
        "summary": summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    run()
