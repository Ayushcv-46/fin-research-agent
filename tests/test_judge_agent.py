from unittest.mock import patch, MagicMock
import pytest
from agents.llm_client import LLM_BACKEND
from agents.judge_agent import (
    judge_agent_node,
    detect_finetuned_capabilities,
    _generate_finetuned_text,
)
from agents.prompts.judge_prompt import FINETUNED_INSTRUCTION_TEXT



def _mock_llm_response(text: str):
    resp = MagicMock()
    resp.content = text
    return resp


def test_judge_api_mode_valid_response():
    good_json = '{"grounding": 8, "completeness": 7, "clarity": 9, "overall": 8, "flagged_issues": []}'
    with patch("agents.judge_agent.llm") as mock_llm, \
         patch("agents.judge_agent.JUDGE_MODE", "api"):
        mock_llm.invoke.return_value = _mock_llm_response(good_json)

        state = {"report_draft": {"summary": "x"}, "retrieved_chunks": []}
        result = judge_agent_node(state)

        assert result["judge_score"]["overall"] == 8
        assert result["judge_score"]["flagged_issues"] == []


def test_request_judge_mode_overrides_startup_default():
    cap = {"available": True, "backend": "finetuned_remote", "model": "qwen-judge", "base_model": None, "reason": None}
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent._judge_with_finetuned", return_value={"judge_score": {"overall": 7}, "evaluation_status": "success"}) as finetuned:
        result = judge_agent_node({"judge_mode": "finetuned", "report_draft": {}, "retrieved_chunks": []})
    finetuned.assert_called_once()
    assert result["judge_score"]["overall"] == 7


def test_judge_api_mode_fenced_json_response():
    fenced_json = """```json
    {
      "grounding": 9,
      "completeness": 8,
      "clarity": 9,
      "overall": 9,
      "flagged_issues": []
    }
    ```"""
    with patch("agents.judge_agent.llm") as mock_llm, \
         patch("agents.judge_agent.JUDGE_MODE", "api"):
        mock_llm.invoke.return_value = _mock_llm_response(fenced_json)

        state = {"report_draft": {"summary": "x"}, "retrieved_chunks": []}
        result = judge_agent_node(state)

        assert result["judge_score"]["overall"] == 9
        assert result["judge_score"]["grounding"] == 9


def test_judge_api_mode_llm_failure_returns_none():
    with patch("agents.judge_agent.llm") as mock_llm, \
         patch("agents.judge_agent.JUDGE_MODE", "api"):
        mock_llm.invoke.side_effect = Exception("API timeout")

        state = {"report_draft": {"summary": "x"}, "retrieved_chunks": []}
        result = judge_agent_node(state)

        assert result["judge_score"] is None
        assert mock_llm.invoke.call_count == 1


def test_judge_api_mode_malformed_json_returns_none():
    with patch("agents.judge_agent.llm") as mock_llm, \
         patch("agents.judge_agent.JUDGE_MODE", "api"):
        mock_llm.invoke.return_value = _mock_llm_response("I refuse to output JSON today.")

        state = {"report_draft": {"summary": "x"}, "retrieved_chunks": []}
        result = judge_agent_node(state)

        assert result["judge_score"] is None
        assert mock_llm.invoke.call_count == 2




def test_judge_skip_flag_bypasses_llm():
    with patch.dict("os.environ", {"SKIP_JUDGE": "true"}):
        state = {"report_draft": {}, "retrieved_chunks": []}
        result = judge_agent_node(state)
        assert result["judge_score"] is None
        assert result["evaluation_status"] == "skipped"
        assert result["actual_judge_backend"] == "none"


def test_judge_preserves_valid_zero_and_five_scores():
    json_with_zero_and_five = '{"grounding": 0, "completeness": 8, "clarity": 7, "overall": 5, "flagged_issues": ["No grounding"]}'
    with patch("agents.judge_agent.llm") as mock_llm, \
         patch("agents.judge_agent.JUDGE_MODE", "api"):
        mock_llm.invoke.return_value = _mock_llm_response(json_with_zero_and_five)
        result = judge_agent_node({"report_draft": {"summary": "x"}, "retrieved_chunks": []})

    assert result["evaluation_status"] == "success"
    assert result["judge_score"]["grounding"] == 0
    assert result["judge_score"]["overall"] == 5


def test_finetuned_judge_mocked_uses_training_prompt_and_parses_json():
    cap = {"available": True, "backend": "finetuned_remote", "model": "finetune/full_adapter_v1", "base_model": None, "reason": None}
    raw_output = '{"grounding": 6, "completeness": 7, "clarity": 8, "overall": 5, "flagged_issues": ["Minor issue"]} ### Instruction: trailing'
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent._generate_finetuned_text", return_value=raw_output) as mock_gen:
        result = judge_agent_node({"judge_mode": "finetuned", "report_draft": {"summary": "s"}, "retrieved_chunks": []})

    prompt_sent = mock_gen.call_args[0][0]
    assert prompt_sent.startswith(f"### Instruction:\n{FINETUNED_INSTRUCTION_TEXT}")
    assert "\n\n### Input:\n" in prompt_sent
    assert prompt_sent.endswith("\n\n### Response:\n")
    assert result["evaluation_status"] == "success"
    assert result["actual_judge_backend"] == "finetuned_remote"
    assert result["actual_model"] == "finetune/full_adapter_v1"
    assert result["judge_score"]["overall"] == 5


def test_finetuned_judge_malformed_json_fails_explicitly_without_default_five():
    cap = {"available": True, "backend": "finetuned_remote", "model": "finetune/full_adapter_v1", "base_model": None, "reason": None}
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent._generate_finetuned_text", return_value="Grounding: good\nNo JSON here") as mock_gen:
        result = judge_agent_node({"judge_mode": "finetuned", "report_draft": {"summary": "s"}, "retrieved_chunks": []})

    assert mock_gen.call_count == 2  # initial + 1 bounded repair attempt
    assert result["judge_score"] is None
    assert result["evaluation_status"] == "failed"
    assert result["evaluation_error"]


def test_finetuned_judge_missing_fields_fails_explicitly():
    cap = {"available": True, "backend": "finetuned_remote", "model": "finetune/full_adapter_v1", "base_model": None, "reason": None}
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent._generate_finetuned_text", return_value='{"grounding": 7}'):
        result = judge_agent_node({"judge_mode": "finetuned", "report_draft": {"summary": "s"}, "retrieved_chunks": []})

    assert result["judge_score"] is None
    assert result["evaluation_status"] == "failed"


def test_finetuned_judge_exception_returns_failed():
    cap = {"available": True, "backend": "finetuned_remote", "model": "finetune/full_adapter_v1", "base_model": None, "reason": None}
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent._generate_finetuned_text", side_effect=RuntimeError("inference crash")):
        result = judge_agent_node({"judge_mode": "finetuned", "report_draft": {"summary": "s"}, "retrieved_chunks": []})

    assert result["judge_score"] is None
    assert result["evaluation_status"] == "failed"
    assert "RuntimeError" in result["evaluation_error"]


def test_finetuned_unavailable_does_not_silently_fallback():
    cap = {"available": False, "backend": None, "model": "finetune/full_adapter_v1", "base_model": None, "reason": "No CUDA"}
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent._judge_with_api") as mock_api:
        result = judge_agent_node({"judge_mode": "finetuned", "report_draft": {}, "retrieved_chunks": []})

    mock_api.assert_not_called()
    assert result["judge_score"] is None
    assert result["evaluation_status"] == "unavailable"
    assert result["actual_judge_backend"] == "none"


def test_finetuned_explicit_fallback_discloses_backend_and_reason():
    cap = {"available": False, "backend": None, "model": "finetune/full_adapter_v1", "base_model": None, "reason": "No CUDA"}
    with patch("agents.judge_agent.detect_finetuned_capabilities", return_value=cap), \
         patch("agents.judge_agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_llm_response('{"grounding": 8, "completeness": 8, "clarity": 8, "overall": 8, "flagged_issues": []}')
        result = judge_agent_node({"judge_mode": "finetuned", "allow_judge_fallback": True, "report_draft": {}, "retrieved_chunks": []})

    assert result["evaluation_status"] == "success"
    assert result["requested_judge_mode"] == "finetuned"
    assert result["actual_judge_backend"] == LLM_BACKEND
    assert result["fallback_reason"] == "No CUDA"


def test_detect_capabilities_missing_adapter_and_unsupported_hw(tmp_path):
    with patch.dict("os.environ", {"FINETUNED_INFERENCE_URL": "", "FINETUNED_ADAPTER_PATH": str(tmp_path / "missing")}):
        cap = detect_finetuned_capabilities()
        assert cap["available"] is False
        assert "not found" in cap["reason"]

    bad_dir = tmp_path / "bad_adapter"
    bad_dir.mkdir()
    (bad_dir / "adapter_config.json").write_text('{"peft_type": "PREFIX_TUNING"}', encoding="utf-8")
    (bad_dir / "adapter_model.safetensors").write_bytes(b"")
    with patch.dict("os.environ", {"FINETUNED_INFERENCE_URL": "", "FINETUNED_ADAPTER_PATH": str(bad_dir)}):
        cap = detect_finetuned_capabilities()
        assert cap["available"] is False
        assert "Incompatible adapter" in cap["reason"]

    with patch.dict("os.environ", {"FINETUNED_INFERENCE_URL": "", "FINETUNED_ADAPTER_PATH": "finetune/full_adapter_v1"}), \
         patch("agents.judge_agent._cuda_available", return_value=False), \
         patch("agents.judge_agent._has_module", side_effect=lambda name: name == "torch"):
        cap = detect_finetuned_capabilities()
        assert cap["available"] is False
        assert "unavailable" in cap["reason"].lower()


def test_generate_finetuned_text_decodes_only_new_tokens():
    import torch

    mock_tokenizer = MagicMock()
    mock_tokenizer.eos_token_id = 2
    mock_tokenizer.return_value = {"input_ids": torch.tensor([[10, 20, 30]])}
    mock_tokenizer.decode.return_value = '{"grounding": 8}'

    mock_model = MagicMock()
    mock_model.device = torch.device("cpu")
    mock_model.generate.return_value = torch.tensor([[10, 20, 30, 40, 50]])

    cap = {"backend": "finetuned_peft_cpu", "model": "finetune/full_adapter_v1", "base_model": "Qwen/Qwen2.5-3B-Instruct"}
    with patch("agents.judge_agent._load_finetuned_model", return_value=(mock_model, mock_tokenizer)):
        out = _generate_finetuned_text("prompt", cap)

    decoded_tensor = mock_tokenizer.decode.call_args[0][0]
    assert decoded_tensor.tolist() == [40, 50]
    assert out == '{"grounding": 8}'


@pytest.mark.live
def test_live_remote_finetuned_judge():
    import os
    if not os.getenv("FINETUNED_INFERENCE_URL"):
        pytest.skip("FINETUNED_INFERENCE_URL not configured")
    result = judge_agent_node({
        "judge_mode": "finetuned",
        "report_draft": {"bull_points": ["Revenue grew 10% (Section: Item 7.)"], "bear_points": [], "summary": "Solid.", "citations": ["Item 7."]},
        "retrieved_chunks": [{"section": "Item 7.", "text": "Revenue grew 10% year over year."}],
    })
    assert result["evaluation_status"] == "success"
    assert result["actual_judge_backend"] == "finetuned_remote"
