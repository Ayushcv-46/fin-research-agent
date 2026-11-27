# Phase 1 Plan: Correctness and Fine-Tuned Judge

## 1. Root Cause Summary (Task 1)
1. **Frontend hardcodes `judge_mode: "api"`** (`frontend/app.js:105`) and `frontend/index.html` has no Judge mode selector.
2. **Endpoints unconditionally reject `finetuned`** (`app/main.py:160-161, 236-237`) with HTTP 422 instead of checking runtime capability.
3. **Training/inference prompt mismatch** (`agents/judge_agent.py:68` vs `notebooks/day28_full_finetune.ipynb:2994-3000`): inference omitted `INSTRUCTION_TEXT` and `### Input:\n`.
4. **Input prompt decoded with output** (`agents/judge_agent.py:71-72`): decoded full `outputs[0]` instead of slicing newly generated tokens `outputs[0][input_len:]`.
5. **Fabricated scores & `overall == 5` overwrite** (`agents/judge_agent.py:85-96`): defaulted missing regex matches to `5`, clamped `0` to `1`, and overwrote valid `overall == 5`.
6. **Hardcoded CUDA + Unsloth** (`agents/judge_agent.py:31-38, 69`): fails on CPU/AMD hardware without NVIDIA CUDA.
7. **Skipped evaluation disguised as 0/10** (`agents/judge_agent.py:131-140`): `SKIP_JUDGE=true` returned numeric `0` scores without status metadata.
8. **Missing transparency metadata** (`db/models.py`, `db/persistence.py`, `app/main.py`): no persistence or API exposure of `requested_judge_mode`, `actual_judge_backend`, `actual_model`, `evaluation_status`, `inference_latency_ms`, `fallback_reason`.

## 2. Implementation Scope
- `agents/prompts/judge_prompt.py`: export `FINETUNED_INSTRUCTION_TEXT` matching training data (`finetune/generate_dataset.py`).
- `agents/json_utils.py`: safe first-JSON-object extraction using `json.JSONDecoder.raw_decode` fallback so trailing tokens don't break parsing.
- `agents/judge_agent.py`:
  - `detect_finetuned_capabilities()` supporting `finetuned_remote` (`FINETUNED_INFERENCE_URL`), `finetuned_unsloth` (CUDA + Unsloth), `finetuned_peft` (CUDA + transformers/peft), and opt-in `finetuned_peft_cpu` (`FINETUNED_ALLOW_CPU=true` + non-4bit `FINETUNED_BASE_MODEL`).
  - Remove fabricated prose defaults and `overall == 5` overwrite; use Pydantic `JudgeScore` with bounded repair retry (1 retry); return explicit `failed` status on parse failure.
  - Decode only newly generated tokens; align prompt with Alpaca training format.
  - Distinguish `success`, `failed`, `skipped`, and `unavailable` statuses; measure `inference_latency_ms`.
- `agents/graph.py`: add evaluation metadata fields to `GraphState`.
- `app/schemas.py` & `app/main.py`: add `allow_judge_fallback: bool = False`, `GET /judge/capabilities`, shared judge mode validation for `/report` and `/report/stream`, explicit fallback disclosure, and metadata in `build_ui_payload`.
- `db/models.py`, `db/session.py`, `db/persistence.py`: additive SQLite columns for evaluation metadata; mark legacy rows without metadata as `"unknown"`.
- `frontend/index.html` & `frontend/app.js`: Judge mode selector, fallback checkbox, capability hint, and transparent evaluation metadata display.
- `tests/`: comprehensive offline unit/integration tests + opt-in live test marker.

## 3. Completion Status
- Implementation complete; CodeRabbit review completed (16 findings triaged, valid findings fixed).
- Offline test suite verified after final edits.
