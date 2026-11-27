import json
import os
import tempfile
import threading
import time
from typing import Any, Optional

CACHE_FILE = "data/cache_store.json"
_CACHE_LOCK = threading.RLock()


def _load_cache() -> dict:
    """Read the entire cache file from disk into a Python dict."""
    with _CACHE_LOCK:
        if not os.path.exists(CACHE_FILE):
            return {}
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}


def _save_cache(cache: dict) -> None:
    """Atomically write the entire cache dict back to disk via temp file + os.replace."""
    with _CACHE_LOCK:
        cache_dir = os.path.dirname(os.path.abspath(CACHE_FILE)) or "."
        os.makedirs(cache_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix=".cache_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=2)
            os.replace(tmp_path, CACHE_FILE)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise


def get_cached(key: str, ttl_hours: int = 24) -> Optional[Any]:
    """
    Look up `key` in the cache.
    Returns the cached value if it exists AND is still within ttl_hours.
    Returns None if missing or expired.
    """
    with _CACHE_LOCK:
        cache = _load_cache()
        entry = cache.get(key)

        if entry is None:
            return None

        age_seconds = time.time() - entry["timestamp"]
        age_hours = age_seconds / 3600

        if age_hours > ttl_hours:
            return None  # stale, treat as a cache miss

        return entry["value"]


def set_cached(key: str, value: Any) -> None:
    """Save `value` under `key`, stamped with the current time."""
    with _CACHE_LOCK:
        cache = _load_cache()
        cache[key] = {
            "value": value,
            "timestamp": time.time(),
        }
        _save_cache(cache)
