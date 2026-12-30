"""Optional exploratory RAGAS evaluation using the configured shared chat backend.

Scores are approximate LLM-as-judge signals. No generated answer is used as its
own reference; RAGAS faithfulness and answer relevancy do not need one here.
"""
import math
from typing import Any, Optional

try:
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import faithfulness, answer_relevancy
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_huggingface import HuggingFaceEmbeddings
    from datasets import Dataset
    from ragas.dataset_schema import EvaluationResult
    from ragas.run_config import RunConfig
    RAGAS_AVAILABLE = True
except ImportError as exc:
    RAGAS_AVAILABLE = False
    print(f"[WARNING] RAGAS not available ({exc}).")

_wrappers = None


def ragas_run_options(backend):
    if backend == "modelmux":
        from agents.llm_client import MODELMUX_TIMEOUT_SECONDS

        # RAGAS counts total attempts, so 1 gives ModelMux sole control of transport retries.
        return {"run_config": RunConfig(timeout=int(MODELMUX_TIMEOUT_SECONDS) + 5, max_retries=1, max_workers=2)}
    return {}


def get_ragas_wrappers():
    global _wrappers
    if _wrappers is None:
        from agents.llm_client import LLM_BACKEND, llm

        via_gateway = LLM_BACKEND == "modelmux"
        # RAGAS mutates client attributes. Keep those changes off the shared graph client.
        _wrappers = (
            LangchainLLMWrapper(llm.model_copy(), bypass_n=via_gateway),
            LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")),
        )
    return _wrappers


def run_ragas_evaluation(pipeline_results: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    from agents.llm_client import LLM_BACKEND, LLM_MODEL

    metadata = {"llm_backend": LLM_BACKEND, "llm_model": LLM_MODEL}
    if not RAGAS_AVAILABLE:
        return {**metadata, "error": "ragas not installed"}
    rows = [p for p in pipeline_results if p.get("retrieved_chunks") and p.get("final_report")]
    if not rows:
        return {**metadata, "error": "no evaluable rows (missing chunks or report)"}
    dataset = Dataset.from_dict({
        "user_input": [p["question"] for p in rows],
        "response": [p["final_report"] for p in rows],
        "retrieved_contexts": [[c["text"] for c in p["retrieved_chunks"]] for p in rows],
    })
    try:
        judge, embeddings = get_ragas_wrappers()
        faithfulness.reproducibility = 1
        answer_relevancy.reproducibility = 1
        result = ragas_evaluate(dataset=dataset, metrics=[faithfulness, answer_relevancy],
                                llm=judge, embeddings=embeddings, raise_exceptions=False,
                                **ragas_run_options(LLM_BACKEND))
        if not isinstance(result, EvaluationResult):
            raise RuntimeError("ragas.evaluate() returned an Executor instead of EvaluationResult")
        scores = dict(metadata)
        for name in ("faithfulness", "answer_relevancy"):
            vals = []
            for row in result.scores:
                try:
                    value = float(row[name])
                    if not math.isnan(value):
                        vals.append(value)
                except (KeyError, TypeError, ValueError):
                    continue
            scores[name] = round(sum(vals) / len(vals), 3) if vals else None
        return scores
    except Exception as exc:
        return {**metadata, "error": str(exc)}
