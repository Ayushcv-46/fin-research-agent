import importlib.util
import json
import logging
import os
import threading
import time

import httpx
from pydantic import BaseModel, Field

from agents.json_utils import invoke_json, parse_and_validate_json
from agents.llm_client import LLM_BACKEND, LLM_MODEL, llm
from agents.prompts.judge_prompt import build_judge_prompt, format_finetuned_judge_prompt

logger = logging.getLogger(__name__)


class JudgeScore(BaseModel):
    grounding: int = Field(ge=0, le=10)
    completeness: int = Field(ge=0, le=10)
    clarity: int = Field(ge=0, le=10)
    overall: int = Field(ge=0, le=10)
    flagged_issues: list[str] = Field(default_factory=list)


JUDGE_MODE = os.getenv("JUDGE_MODE", "api")  # "api" or "finetuned"

_finetuned_model = None
_finetuned_tokenizer = None
_finetuned_loaded_key = None
_finetuned_load_lock = threading.Lock()


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _cuda_available() -> bool:
    if not _has_module("torch"):
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def detect_finetuned_capabilities() -> dict:
    """Detect whether fine-tuned Judge inference is available in the current runtime."""
    remote_url = os.getenv("FINETUNED_INFERENCE_URL", "").strip()
    adapter_path = os.getenv("FINETUNED_ADAPTER_PATH", "finetune/full_adapter_v1").strip()
    model_id = os.getenv("FINETUNED_MODEL_ID", "").strip() or adapter_path

    if remote_url:
        return {
            "available": True,
            "backend": "finetuned_remote",
            "model": model_id,
            "base_model": None,
            "reason": None,
        }

    config_path = os.path.join(adapter_path, "adapter_config.json")
    has_weights = any(
        os.path.isfile(os.path.join(adapter_path, fname))
        for fname in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not os.path.isdir(adapter_path) or not os.path.isfile(config_path) or not has_weights:
        return {
            "available": False,
            "backend": None,
            "model": adapter_path,
            "base_model": None,
            "reason": f"Fine-tuned LoRA adapter config/weights not found at '{adapter_path}' and FINETUNED_INFERENCE_URL is not set.",
        }

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
    except Exception as exc:
        return {
            "available": False,
            "backend": None,
            "model": adapter_path,
            "base_model": None,
            "reason": f"Invalid adapter_config.json at '{adapter_path}': {exc}",
        }

    if not isinstance(adapter_cfg, dict):
        return {
            "available": False,
            "backend": None,
            "model": adapter_path,
            "base_model": None,
            "reason": f"Invalid adapter_config.json at '{adapter_path}': expected JSON object.",
        }

    base_model = adapter_cfg.get("base_model_name_or_path")
    peft_type = adapter_cfg.get("peft_type")
    if not isinstance(base_model, str) or not base_model.strip() or peft_type != "LORA":
        return {
            "available": False,
            "backend": None,
            "model": adapter_path,
            "base_model": base_model if isinstance(base_model, str) else None,
            "reason": f"Incompatible adapter config at '{adapter_path}' (peft_type={peft_type!r}, base_model={base_model!r}).",
        }

    cuda = _cuda_available()
    if _has_module("unsloth") and cuda:
        return {
            "available": True,
            "backend": "finetuned_unsloth",
            "model": adapter_path,
            "base_model": base_model,
            "reason": None,
        }

    if _has_module("torch") and _has_module("transformers") and _has_module("peft"):
        if cuda:
            return {
                "available": True,
                "backend": "finetuned_peft",
                "model": adapter_path,
                "base_model": base_model,
                "reason": None,
            }
        if os.getenv("FINETUNED_ALLOW_CPU", "false").lower() == "true":
            effective_base = os.getenv("FINETUNED_BASE_MODEL", "").strip() or base_model
            if "bnb-4bit" in effective_base.lower():
                return {
                    "available": False,
                    "backend": None,
                    "model": adapter_path,
                    "base_model": effective_base,
                    "reason": (
                        "Adapter base model uses 4-bit bitsandbytes quantization which requires CUDA. "
                        "Set FINETUNED_BASE_MODEL=Qwen/Qwen2.5-3B-Instruct for CPU inference or configure FINETUNED_INFERENCE_URL."
                    ),
                }
            return {
                "available": True,
                "backend": "finetuned_peft_cpu",
                "model": adapter_path,
                "base_model": effective_base,
                "reason": None,
            }
        return {
            "available": False,
            "backend": None,
            "model": adapter_path,
            "base_model": base_model,
            "reason": (
                "No NVIDIA CUDA GPU detected. Configure FINETUNED_INFERENCE_URL for remote GPU inference, "
                "or set FINETUNED_ALLOW_CPU=true with FINETUNED_BASE_MODEL=Qwen/Qwen2.5-3B-Instruct for CPU inference."
            ),
        }

    missing = [pkg for pkg in ("transformers", "peft") if not _has_module(pkg)]
    return {
        "available": False,
        "backend": None,
        "model": adapter_path,
        "base_model": base_model,
        "reason": (
            f"Fine-tuned Judge runtime is unavailable (no CUDA/Unsloth, missing {', '.join(missing) or 'GPU dependencies'}, "
            "and FINETUNED_INFERENCE_URL is not configured)."
        ),
    }


def _load_finetuned_model(capability: dict):
    global _finetuned_model, _finetuned_tokenizer, _finetuned_loaded_key
    backend = capability["backend"]
    adapter_path = capability["model"]
    base_model = capability["base_model"]
    cache_key = (backend, adapter_path, base_model)

    with _finetuned_load_lock:
        if _finetuned_model is not None and _finetuned_loaded_key == cache_key:
            return _finetuned_model, _finetuned_tokenizer

        if backend == "finetuned_unsloth":
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=adapter_path,
                max_seq_length=6144,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(model)
        else:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            try:
                tokenizer = AutoTokenizer.from_pretrained(adapter_path)
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(base_model)
            dtype = torch.float32 if backend == "finetuned_peft_cpu" else torch.float16
            device_map = None if backend == "finetuned_peft_cpu" else "auto"
            base = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=dtype,
                device_map=device_map,
            )
            model = PeftModel.from_pretrained(base, adapter_path)
            model.eval()

        _finetuned_model = model
        _finetuned_tokenizer = tokenizer
        _finetuned_loaded_key = cache_key
        return _finetuned_model, _finetuned_tokenizer


def _generate_finetuned_text(formatted_prompt: str, capability: dict) -> str:
    backend = capability["backend"]
    if backend == "finetuned_remote":
        url = os.getenv("FINETUNED_INFERENCE_URL", "").strip()
        if not url.endswith("/completions"):
            url = url.rstrip("/") + "/v1/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("FINETUNED_INFERENCE_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": capability["model"],
            "prompt": formatted_prompt,
            "max_tokens": 300,
            "temperature": 0.0,
        }
        response = httpx.post(url, json=payload, headers=headers, timeout=60.0)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            if data.get("choices"):
                choice = data["choices"][0]
                return choice.get("text") or choice.get("message", {}).get("content", "")
            return data.get("generated_text") or data.get("text") or ""
        return str(data)

    import torch

    model, tokenizer = _load_finetuned_model(capability)
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=5800,
    )
    device = "cuda" if backend == "finetuned_unsloth" else getattr(model, "device", torch.device("cpu"))
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _judge_with_api(
    prompt: str,
    requested_mode: str = "api",
    fallback_reason: str | None = None,
) -> dict:
    json_instructions = """
Please output ONLY a valid JSON object matching the following structure exactly. Do not wrap it in markdown block quotes or add any extra text before or after:
{
  "grounding": 0,
  "completeness": 0,
  "clarity": 0,
  "overall": 0,
  "flagged_issues": ["string", "string", ...]
}
"""
    full_prompt = prompt + json_instructions
    start = time.perf_counter()

    try:
        validated_score = invoke_json(llm, full_prompt, JudgeScore)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "judge_score": validated_score.model_dump(),
            "requested_judge_mode": requested_mode,
            "actual_judge_backend": LLM_BACKEND,
            "actual_model": LLM_MODEL,
            "evaluation_status": "success",
            "inference_latency_ms": latency_ms,
            "fallback_reason": fallback_reason,
            "evaluation_error": None,
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.exception("Judge API evaluation failed: %s", e)
        return {
            "judge_score": None,
            "requested_judge_mode": requested_mode,
            "actual_judge_backend": LLM_BACKEND,
            "actual_model": LLM_MODEL,
            "evaluation_status": "failed",
            "inference_latency_ms": latency_ms,
            "fallback_reason": fallback_reason,
            "evaluation_error": str(e),
        }


def _judge_with_finetuned(prompt: str, capability: dict | None = None) -> dict:
    cap = capability or detect_finetuned_capabilities()
    if not cap["available"]:
        return {
            "judge_score": None,
            "requested_judge_mode": "finetuned",
            "actual_judge_backend": "none",
            "actual_model": None,
            "evaluation_status": "unavailable",
            "inference_latency_ms": 0.0,
            "fallback_reason": None,
            "evaluation_error": cap["reason"],
        }

    formatted = format_finetuned_judge_prompt(prompt)
    start = time.perf_counter()
    try:
        raw_response = _generate_finetuned_text(formatted, cap)
        try:
            validated = parse_and_validate_json(raw_response, JudgeScore)
        except ValueError:
            repair_prompt = (
                formatted
                + 'Return ONLY valid JSON matching {"grounding": int, "completeness": int, '
                '"clarity": int, "overall": int, "flagged_issues": [str]}.\n{'
            )
            repaired_raw = _generate_finetuned_text(repair_prompt, cap)
            try:
                validated = parse_and_validate_json(repaired_raw, JudgeScore)
            except ValueError:
                if not repaired_raw.lstrip().startswith("{"):
                    repaired_raw = "{" + repaired_raw
                validated = parse_and_validate_json(repaired_raw, JudgeScore)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "judge_score": validated.model_dump(),
            "requested_judge_mode": "finetuned",
            "actual_judge_backend": cap["backend"],
            "actual_model": cap["model"],
            "evaluation_status": "success",
            "inference_latency_ms": latency_ms,
            "fallback_reason": None,
            "evaluation_error": None,
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.exception("Fine-tuned judge evaluation failed: %s", e)
        public_error = (
            "Fine-tuned judge output could not be validated."
            if isinstance(e, ValueError)
            else f"Fine-tuned judge inference failed: {type(e).__name__}"
        )
        return {
            "judge_score": None,
            "requested_judge_mode": "finetuned",
            "actual_judge_backend": cap["backend"],
            "actual_model": cap["model"],
            "evaluation_status": "failed",
            "inference_latency_ms": latency_ms,
            "fallback_reason": None,
            "evaluation_error": public_error,
        }


def judge_agent_node(state: dict) -> dict:
    requested_mode = state.get("judge_mode", JUDGE_MODE)
    if os.environ.get("SKIP_JUDGE", "false") == "true":
        return {
            "judge_score": None,
            "requested_judge_mode": requested_mode,
            "actual_judge_backend": "none",
            "actual_model": None,
            "evaluation_status": "skipped",
            "inference_latency_ms": 0.0,
            "fallback_reason": None,
            "evaluation_error": "Evaluation skipped (SKIP_JUDGE=true).",
        }

    report_draft = state.get("report_draft", {})
    retrieved_chunks = state.get("retrieved_chunks", [])
    prompt = build_judge_prompt(
        report_draft,
        retrieved_chunks,
        fundamentals=state.get("fundamentals"),
        price_data=state.get("price_data"),
    )

    if requested_mode == "finetuned":
        cap = detect_finetuned_capabilities()
        if not cap["available"]:
            if state.get("allow_judge_fallback", False):
                return _judge_with_api(
                    prompt,
                    requested_mode="finetuned",
                    fallback_reason=cap["reason"],
                )
            return {
                "judge_score": None,
                "requested_judge_mode": "finetuned",
                "actual_judge_backend": "none",
                "actual_model": None,
                "evaluation_status": "unavailable",
                "inference_latency_ms": 0.0,
                "fallback_reason": None,
                "evaluation_error": cap["reason"],
            }
        return _judge_with_finetuned(prompt, capability=cap)

    return _judge_with_api(prompt, requested_mode="api")
