"""Persistent Chroma storage with versioned indexes, dense, BM25, and hybrid retrieval."""
from functools import lru_cache
import hashlib
import os
import re
import threading

import chromadb

from retrieval.bm25 import bm25_scores, reciprocal_rank_fusion
from retrieval.chunker import CHUNK_CONFIG_VERSION
from retrieval.embedder import EMBEDDING_MODEL_NAME, embed_text

INDEX_SCHEMA_VERSION = "v2"
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

_client = chromadb.PersistentClient(path="./chroma_db")
_ingest_locks_guard = threading.Lock()
_ingest_locks: dict[str, threading.Lock] = {}


def _get_ingest_lock(collection_key: str) -> threading.Lock:
    with _ingest_locks_guard:
        lock = _ingest_locks.get(collection_key)
        if lock is None:
            lock = threading.Lock()
            _ingest_locks[collection_key] = lock
        return lock


def _collection_name(
    ticker: str,
    filing_id: str | None = None,
    embedding_model: str = EMBEDDING_MODEL_NAME,
    chunk_config: str = CHUNK_CONFIG_VERSION,
) -> str:
    if not filing_id:
        return f"ticker_{ticker.lower()}"  # compatibility with legacy indexes
    normalized = re.sub(r"[^a-zA-Z0-9_-]", "", filing_id)
    version_key = f"{filing_id}|{embedding_model}|{chunk_config}|{INDEX_SCHEMA_VERSION}"
    suffix = hashlib.sha1(version_key.encode()).hexdigest()[:10]
    return f"ticker_{ticker.lower()}_{normalized[-18:]}_{suffix}".lower()


def collection_exists(
    ticker: str,
    filing_id: str | None = None,
    embedding_model: str = EMBEDDING_MODEL_NAME,
    chunk_config: str = CHUNK_CONFIG_VERSION,
) -> bool:
    target = _collection_name(ticker, filing_id, embedding_model, chunk_config)
    if target not in [c.name for c in _client.list_collections()]:
        return False
    return _client.get_collection(name=target).count() > 0


def ingest_filing(
    ticker: str,
    chunks: list[dict],
    filing_id: str | None = None,
    filing_metadata: dict | None = None,
) -> None:
    """Add chunks once to a versioned filing collection; historical indexes remain untouched."""
    if not chunks:
        return
    meta = filing_metadata or {}
    chunk_config = chunks[0].get("chunk_config", CHUNK_CONFIG_VERSION)
    target_name = _collection_name(ticker, filing_id, EMBEDDING_MODEL_NAME, chunk_config)
    with _get_ingest_lock(target_name):
        collection = _client.get_or_create_collection(name=target_name)
        if collection.count() > 0:
            return
        collection.add(
            ids=[str(c.get("id", f"chunk_{i}")) for i, c in enumerate(chunks)],
            documents=[c["text"] for c in chunks],
            embeddings=[c["embedding"] for c in chunks],
            metadatas=[
                {
                    "section": c.get("section", "Unknown"),
                    "chunk_index": int(c.get("chunk_index", i)),
                    "token_count": int(c.get("token_count", 0)),
                    "contains_table": bool(c.get("contains_table", False)),
                    "chunk_config": c.get("chunk_config", chunk_config),
                    "embedding_model": EMBEDDING_MODEL_NAME,
                    "index_version": INDEX_SCHEMA_VERSION,
                    "filing_id": filing_id or "legacy",
                    "accession_number": meta.get("accession_number") or "unknown",
                    "filing_date": meta.get("filing_date") or "unknown",
                    "report_date": meta.get("report_date") or "unknown",
                }
                for i, c in enumerate(chunks)
            ],
        )


def _fetch_dense(collection, query: str, limit: int, where: dict | None) -> list[dict]:
    count = collection.count()
    if count == 0:
        return []
    dense_raw = collection.query(
        query_embeddings=[embed_text(query)],
        n_results=min(limit, count),
        where=where,
    )
    dense = []
    for chunk_id, doc, meta, distance in zip(
        dense_raw["ids"][0],
        dense_raw["documents"][0],
        dense_raw["metadatas"][0],
        dense_raw["distances"][0],
    ):
        dense.append({"id": chunk_id, "text": doc, **meta, "distance": distance, "_rank_source": "dense"})
    return dense


def _fetch_bm25(collection, query: str, limit: int, where: dict | None) -> list[dict]:
    if collection.count() == 0:
        return []
    records = collection.get(where=where, include=["documents", "metadatas"])
    scores = bm25_scores(query, records["documents"])
    bm25 = []
    for idx in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:limit]:
        if scores[idx] <= 0:
            continue
        bm25.append({
            "id": records["ids"][idx],
            "text": records["documents"][idx],
            **records["metadatas"][idx],
            "bm25_score": scores[idx],
            "_rank_source": "bm25",
        })
    return bm25


@lru_cache(maxsize=1)
def _get_reranker():
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(RERANKER_MODEL_NAME)
    except Exception:
        return CrossEncoder(RERANKER_MODEL_NAME, local_files_only=True)


def rerank_results(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Optionally rerank retrieved candidates using a local CrossEncoder."""
    if not candidates or len(candidates) <= 1:
        return candidates[:top_k]
    reranker = _get_reranker()
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)
    scored = []
    for item, score in zip(candidates, scores):
        copy_item = dict(item)
        copy_item["rerank_score"] = float(score)
        scored.append(copy_item)
    return sorted(scored, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


def query_filing(
    ticker: str,
    query: str,
    top_k: int = 5,
    section_filter: str | None = None,
    search_mode: str = "dense",
    filing_id: str | None = None,
    rerank: bool = False,
    chunk_config: str = CHUNK_CONFIG_VERSION,
) -> list[dict]:
    if search_mode not in {"dense", "bm25", "hybrid"}:
        raise ValueError("search_mode must be one of: dense, bm25, hybrid")

    collection = _client.get_or_create_collection(
        name=_collection_name(ticker, filing_id, EMBEDDING_MODEL_NAME, chunk_config)
    )
    if collection.count() == 0:
        return []

    where = {"section": section_filter} if section_filter else None
    fetch_k = max(20, top_k) if (search_mode == "hybrid" or rerank) else top_k

    if search_mode == "dense":
        results = _fetch_dense(collection, query, fetch_k, where)
    elif search_mode == "bm25":
        results = _fetch_bm25(collection, query, fetch_k, where)
    else:
        dense = _fetch_dense(collection, query, fetch_k, where)
        bm25 = _fetch_bm25(collection, query, fetch_k, where)
        results = reciprocal_rank_fusion(dense, bm25, limit=fetch_k if rerank else top_k)

    if rerank and results:
        results = rerank_results(query, results, top_k=top_k)
    else:
        results = results[:top_k]

    for item in results:
        item.pop("_rank_source", None)
    return results
