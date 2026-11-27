"""Bounded exponential-backoff retries and untrusted text sanitization."""
import re
import time
from typing import Callable, TypeVar

import requests

T = TypeVar("T")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def sanitize_untrusted_text(text: str, max_chars: int | None = None) -> str:
    """Strip control characters and neutralize prompt delimiter tags in untrusted text."""
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(text))
    cleaned = re.sub(r"</untrusted_", "< /untrusted_", cleaned, flags=re.IGNORECASE)
    if max_chars is not None and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned.strip()


def is_transient_http_error(exc: Exception) -> bool:
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in _TRANSIENT_STATUS_CODES
    return False


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    should_retry: Callable[[Exception], bool] = is_transient_http_error,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute fn with bounded exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts or not should_retry(exc):
                raise
            sleep_fn(base_delay * (2 ** attempt))
    raise last_exc  # pragma: no cover
