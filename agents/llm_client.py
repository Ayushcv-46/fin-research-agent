"""Shared text chat client for the research and evaluation pipelines."""

import os
from urllib.parse import urlsplit

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

MODELMUX_TIMEOUT_SECONDS = 45.0


def build_llm() -> tuple[str, ChatOpenAI]:
    """Configure just the selected backend. Backend changes take effect on restart."""
    backend = os.getenv("LLM_BACKEND", "gemini").strip().lower()
    if backend == "gemini":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is required when LLM_BACKEND=gemini.")
        return backend, ChatOpenAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.2,
            top_p=0.7,
            max_tokens=2048,
            timeout=120.0,
            max_retries=3,
        )
    if backend != "modelmux":
        raise RuntimeError("LLM_BACKEND must be gemini or modelmux.")

    key = os.getenv("MODELMUX_API_KEY", "").strip()
    model = os.getenv("MODELMUX_MODEL", "").strip()
    if not key or not model:
        raise RuntimeError(
            "MODELMUX_API_KEY and MODELMUX_MODEL are required when LLM_BACKEND=modelmux."
        )
    base_url = (
        os.getenv("MODELMUX_BASE_URL", "http://localhost:8080/v1").strip().rstrip("/")
    )
    try:
        url = urlsplit(base_url)
        valid = (
            url.scheme in {"http", "https"}
            and url.hostname
            and url.path.endswith("/v1")
            and not (url.username or url.password or url.query or url.fragment)
        )
    except ValueError:
        valid = False
    if not valid:
        raise RuntimeError(
            "MODELMUX_BASE_URL must be an HTTP(S) API base URL ending in /v1."
        )

    return backend, ChatOpenAI(
        model=model,
        api_key=key,
        base_url=base_url,
        temperature=0.2,
        max_tokens=2048,
        streaming=False,
        disable_streaming=True,
        stream_usage=False,
        use_responses_api=False,
        # The standard gateway owns the 30-second upstream budget and retries.
        timeout=MODELMUX_TIMEOUT_SECONDS,
        max_retries=0,
    )


LLM_BACKEND, llm = build_llm()
LLM_MODEL = llm.model_name


def call_llm(prompt: str) -> str:
    """Send a prompt to the configured backend and return its response text."""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)
