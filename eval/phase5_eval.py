"""Reproducible Phase 5 evaluation for retrieval, cold/warm latency, and Judge leakage/validity."""
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import tempfile
import time

import chromadb

from agents.judge_agent import JudgeScore
from retrieval import vector_store
from retrieval.chunker import chunk_filing
from retrieval.embedder import get_embedder


def _eval_queries(queries: list[dict], ticker: str, filing_id: str, search_mode: str) -> dict:
    section_hits = 0
    evidence_hits = 0
    reciprocal_ranks = []
    latencies_ms = []

    for q in queries:
        t0 = time.perf_counter()
        results = vector_store.query_filing(
            ticker,
            q["question"],
            top_k=5,
            search_mode=search_mode,
            filing_id=filing_id,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        sections = [r.get("section") for r in results]
        expected_secs = set(q["expected_sections"])
        if expected_secs.intersection(sections):
            section_hits += 1

        rank = next((i for i, s in enumerate(sections, start=1) if s in expected_secs), None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)

        joined_text = "\n".join(r.get("text", "") for r in results).lower()
        if all(ev.lower() in joined_text for ev in q["expected_evidence"]):
            evidence_hits += 1

    n = len(queries)
    return {
        "queries": n,
        "section_recall_at_5": round(section_hits / n, 3),
        "evidence_recall_at_5": round(evidence_hits / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "avg_ms": round(statistics.mean(latencies_ms), 2),
        "p95_ms": round(sorted(latencies_ms)[min(n - 1, int(0.95 * n))], 2),
    }


def _check_finetune_leakage_and_val() -> dict:
    train_path = Path("finetune/train.jsonl")
    val_path = Path("finetune/val.jsonl")
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    train_inputs = {r["input"] for r in train_rows}
    val_inputs = {r["input"] for r in val_rows}
    exact_overlap = len(train_inputs & val_inputs)

    train_prefixes = {r["input"][:300] for r in train_rows}
    val_prefixes = {r["input"][:300] for r in val_rows}
    prefix_overlap = len(train_prefixes & val_prefixes)

    valid_count = 0
    for row in val_rows:
        try:
            JudgeScore(**json.loads(row["output"]))
            valid_count += 1
        except Exception:
            pass

    return {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "exact_input_overlap": exact_overlap,
        "prefix_300_overlap": prefix_overlap,
        "val_schema_valid_rate": round(valid_count / max(len(val_rows), 1), 3),
        "val_schema_valid_count": valid_count,
    }


def run(output_path: Path = Path("results/phase5_eval_results.json")) -> dict:
    dataset = json.loads(Path("eval/phase5_eval_dataset.json").read_text(encoding="utf-8"))
    corpus_text = dataset["corpus_text"]
    queries = dataset["queries"]

    # Warm embedder once before timing cold ingestion vs warm query.
    get_embedder()

    orig_client = vector_store._client
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        vector_store._client = chromadb.PersistentClient(path=tmp_dir)
        try:
            ticker = "APEX"
            filing_id = "0000000001-25-000001"

            t_cold_start = time.perf_counter()
            chunks = chunk_filing(corpus_text)
            vector_store.ingest_filing(ticker, chunks, filing_id, {"accession_number": filing_id})
            cold_ingest_ms = round((time.perf_counter() - t_cold_start) * 1000, 2)

            t_first_q = time.perf_counter()
            vector_store.query_filing(ticker, queries[0]["question"], top_k=5, search_mode="hybrid", filing_id=filing_id)
            first_query_ms = round((time.perf_counter() - t_first_q) * 1000, 2)

            retrieval = {
                mode: _eval_queries(queries, ticker, filing_id, mode)
                for mode in ("dense", "bm25", "hybrid")
            }

            max_tok = max(c["token_count"] for c in chunks)
            table_chunks = sum(1 for c in chunks if c["contains_table"])
        finally:
            vector_store._client = orig_client

    leakage = _check_finetune_leakage_and_val()
    agreement_path = Path("results/judge_agreement.json")
    historical_agreement = json.loads(agreement_path.read_text(encoding="utf-8")).get("aggregate_stats") if agreement_path.exists() else None

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset["metadata"],
        "chunking": {
            "num_chunks": len(chunks),
            "max_token_count": max_tok,
            "table_chunks": table_chunks,
            "smoke_test_note": "Corpus has <= 5 chunks; Recall@5 is non-discriminative here. Use eval/multi_filing_eval.py for ranking evaluation." if len(chunks) <= 5 else None,
        },
        "cold_vs_warm": {
            "cold_chunk_embed_ingest_ms": cold_ingest_ms,
            "first_hybrid_query_ms": first_query_ms,
            "warm_hybrid_avg_ms": retrieval["hybrid"]["avg_ms"],
        },
        "retrieval_comparison": retrieval,
        "finetune_leakage_and_val": leakage,
        "historical_colab_t4_judge_agreement": historical_agreement,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    run()
