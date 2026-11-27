"""
retrieval/embedder.py

Provides embedding generation using SentenceTransformer with lazy loading,
LRU caching, offline fallback, and tokenizer helpers.
"""
from functools import lru_cache
import os

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_MAX_TOKENS = 256


@lru_cache(maxsize=1)
def get_embedder():
    """Lazily loads and caches the SentenceTransformer model instance."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception:
        return SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)


def warm_up_embedder() -> None:
    """Pre-loads the SentenceTransformer model into memory (e.g. at server startup)."""
    get_embedder()


@lru_cache(maxsize=1)
def _get_tokenizer():
    try:
        model = get_embedder()
        tok = getattr(model, "tokenizer", None)
        if tok is not None and callable(getattr(tok, "encode", None)):
            return tok
    except Exception:
        pass
    return None


def count_tokens(text: str) -> int:
    """Count tokens using the active embedding tokenizer, with whitespace fallback."""
    if not text:
        return 0
    tok = _get_tokenizer()
    if tok is not None:
        encoded = tok.encode(text, add_special_tokens=False)
        if isinstance(encoded, list):
            return len(encoded)
    return len(text.split())


def split_text_by_tokens(text: str, max_tokens: int, overlap_tokens: int = 0) -> list[str]:
    """Split oversized text into token-bounded pieces using the embedding tokenizer."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not text or not text.strip():
        return []
    step = max(1, max_tokens - max(0, overlap_tokens))
    tok = _get_tokenizer()
    if tok is not None and callable(getattr(tok, "decode", None)):
        ids = tok.encode(text, add_special_tokens=False)
        if isinstance(ids, list) and ids:
            if len(ids) <= max_tokens:
                return [text.strip()]
            pieces = []
            for start in range(0, len(ids), step):
                chunk_ids = ids[start : start + max_tokens]
                piece = tok.decode(chunk_ids, skip_special_tokens=True).strip()
                if piece:
                    pieces.append(piece)
                if start + max_tokens >= len(ids):
                    break
            return pieces

    words = text.split()
    if len(words) <= max_tokens:
        return [text.strip()]
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start : start + max_tokens]))
        if start + max_tokens >= len(words):
            break
    return pieces


def embed_text(text: str) -> list[float]:
    """Embed a single string into a list of floats (vector)."""
    model = get_embedder()
    embedding = model.encode(text)
    return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)


def embed_chunks(chunks):
    if not chunks:
        return []

    is_dict = isinstance(chunks[0], dict)
    if is_dict:
        texts = [c["text"] for c in chunks]
    else:
        texts = [chunk_text for chunk_text, section_label in chunks]

    model = get_embedder()
    embeddings = model.encode(texts)

    result = []
    for chunk, embedding in zip(chunks, embeddings):
        emb_list = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
        if is_dict:
            c_copy = dict(chunk)
            c_copy["embedding"] = emb_list
            result.append(c_copy)
        else:
            chunk_text, section_label = chunk
            result.append((chunk_text, section_label, emb_list))

    return result
