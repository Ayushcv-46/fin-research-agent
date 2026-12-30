import asyncio
import json
from functools import partial

import httpx
import pytest
from langchain_openai import ChatOpenAI
from openai import InternalServerError

from agents import judge_agent, llm_client


@pytest.fixture
def gateway_env(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "modelmux")
    monkeypatch.setenv("MODELMUX_API_KEY", "test-tenant-key")
    monkeypatch.setenv("MODELMUX_MODEL", "gateway-model")
    monkeypatch.delenv("MODELMUX_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_default_gemini_payload(monkeypatch):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-for-test")

    def complete(request):
        body = json.loads(request.content)
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["authorization"] == "Bearer test-gemini-key"
        assert body["model"] == "gemini-for-test"
        assert body["top_p"] == 0.7
        return completion()

    with httpx.Client(transport=httpx.MockTransport(complete)) as http:
        monkeypatch.setattr(
            llm_client, "ChatOpenAI", partial(ChatOpenAI, http_client=http)
        )
        backend, client = llm_client.build_llm()
        assert backend == "gemini"
        assert client.request_timeout == 120.0 and client.max_retries == 3
        assert client.invoke("test").content == "Hello"


def completion():
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "created": 1,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello"},
                    "finish_reason": "stop",
                }
            ],
            "model": "served-model",
        },
    )


def test_gateway_wire_payload_and_no_nested_retry(gateway_env, monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        payload = json.loads(request.content)
        assert set(payload) <= {
            "model",
            "messages",
            "temperature",
            "max_completion_tokens",
            "n",
            "stream",
        }
        assert payload["model"] == "gateway-model"
        assert payload["max_completion_tokens"] == 2048
        assert not payload.get("stream") and payload.get("n", 1) == 1
        assert str(request.url) == "http://localhost:8080/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-tenant-key"
        return (
            completion()
            if len(calls) == 1
            else httpx.Response(503, json={"error": {"message": "unavailable"}})
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(
            llm_client, "ChatOpenAI", partial(ChatOpenAI, http_client=http)
        )
        backend, client = llm_client.build_llm()
        assert backend == "modelmux"
        assert client.request_timeout == 45.0 and client.max_retries == 0
        assert client.disable_streaming and client.use_responses_api is False
        assert client.invoke("test").response_metadata["model_name"] == "served-model"
        with pytest.raises(InternalServerError):
            client.invoke("test")
        assert len(calls) == 2


@pytest.mark.parametrize("setting", ["MODELMUX_API_KEY", "MODELMUX_MODEL"])
def test_gateway_requires_its_own_settings(gateway_env, monkeypatch, setting):
    monkeypatch.delenv(setting)
    monkeypatch.setenv("GEMINI_API_KEY", "available-direct-key")
    with pytest.raises(RuntimeError, match=setting):
        llm_client.build_llm()


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "missing")
    with pytest.raises(RuntimeError, match="LLM_BACKEND"):
        llm_client.build_llm()


def test_api_judge_metadata(monkeypatch):
    monkeypatch.setattr(judge_agent, "LLM_BACKEND", "modelmux")
    monkeypatch.setattr(judge_agent, "LLM_MODEL", "gateway-model")
    monkeypatch.setattr(
        judge_agent,
        "invoke_json",
        lambda *_: judge_agent.JudgeScore(
            grounding=8,
            completeness=7,
            clarity=9,
            overall=8,
            flagged_issues=[],
        ),
    )
    result = judge_agent.judge_agent_node({"judge_mode": "api"})
    assert result["evaluation_status"] == "success"
    assert result["actual_judge_backend"] == "modelmux"
    assert result["actual_model"] == "gateway-model"


def test_ragas_gateway_batches_single_choice_requests(gateway_env, monkeypatch):
    from langchain_core.prompt_values import StringPromptValue

    from eval import ragas_eval

    payloads = []

    def handle(request):
        payloads.append(json.loads(request.content))
        return completion()

    async def generate():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            monkeypatch.setattr(
                llm_client, "ChatOpenAI", partial(ChatOpenAI, http_async_client=http)
            )
            backend, client = llm_client.build_llm()
            monkeypatch.setattr(llm_client, "LLM_BACKEND", backend)
            monkeypatch.setattr(llm_client, "LLM_MODEL", client.model_name)
            monkeypatch.setattr(llm_client, "llm", client)
            monkeypatch.setattr(
                ragas_eval, "HuggingFaceEmbeddings", lambda **kwargs: object()
            )
            monkeypatch.setattr(ragas_eval, "LangchainEmbeddingsWrapper", lambda x: x)
            monkeypatch.setattr(ragas_eval, "_wrappers", None)
            wrapper, _ = ragas_eval.get_ragas_wrappers()
            config = ragas_eval.ragas_run_options(backend)["run_config"]
            assert config.max_retries == 1
            wrapper.set_run_config(config)
            response = await wrapper.agenerate_text(StringPromptValue(text="test"), n=3)
            assert len(response.generations[0]) == 3
            assert client.n in (None, 1) and client.request_timeout == 45
            assert ragas_eval.run_ragas_evaluation([])["llm_model"] == "gateway-model"

    asyncio.run(generate())
    assert len(payloads) == 3
    assert all(body.get("n", 1) == 1 and "top_p" not in body for body in payloads)
