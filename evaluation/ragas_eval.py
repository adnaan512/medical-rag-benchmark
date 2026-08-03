"""
RAGAS evaluation harness — updated for ragas 0.2.x.

For each embedding model under test, this module:
  1. Runs every question in the evaluation set through the live RAG
     pipeline (retrieval + Qwen 3 8B Instruct generation).
  2. Assembles a RAGAS-compatible dataset.
  3. Scores the run with four metrics:
       - Recall@5              -> RAGAS ContextRecall  at k=5
       - Faithfulness          -> RAGAS Faithfulness
       - Answer Correctness    -> RAGAS AnswerCorrectness
       - Hallucination Rate    -> 1 - faithfulness (unsupported-claim rate)

ragas 0.2.x field names (breaking change from 0.1.x):
  question     -> user_input
  answer       -> response
  contexts     -> retrieved_contexts  (list[list[str]])
  ground_truth -> reference

The eval set format (JSON) is a list of objects:
    {
      "question": "...",
      "ground_truth": "..."   # reference answer written by a human
    }
See data/sample_eval_set/eval_questions.json for a template.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd

from app.core.rag_pipeline import RagPipeline


def _load_eval_set(path: str) -> list[dict]:
    with open(path, "r") as f:
        return json.load(f)


def _hallucination_rate(faithfulness_scores: list[float]) -> float:
    """RAGAS Faithfulness = fraction of claims supported by context.
    Its complement is the hallucination rate (fraction of unsupported claims)."""
    if not faithfulness_scores:
        return float("nan")
    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
    return round(1 - avg_faithfulness, 4)


def _run_pipeline_for_model(
    pipeline: RagPipeline, embedding_model: str, eval_set: list[dict], top_k: int
) -> dict:
    """Returns a dict of lists ready for datasets.Dataset.from_dict()."""
    user_inputs, responses, retrieved_contexts, references = [], [], [], []

    for item in eval_set:
        question = item["question"]
        result = pipeline.query(question, embedding_model=embedding_model, top_k=top_k)
        user_inputs.append(question)
        responses.append(result.answer)
        # retrieved_contexts must be list[list[str]] in ragas 0.2.x
        retrieved_contexts.append([c.text for c in result.citations])
        references.append(item.get("ground_truth", ""))

    return {
        "user_input": user_inputs,
        "response": responses,
        "retrieved_contexts": retrieved_contexts,
        "reference": references,
    }


def _score_with_ragas(data: dict) -> dict:
    """Runs the RAGAS 0.2.x metric suite using local Qwen3 8B as judge LLM.
    Imported lazily so RAGAS's heavy dependency tree is only loaded during
    evaluation runs, not during normal ingest/query traffic."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import AnswerCorrectness, ContextRecall, Faithfulness
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI
    from app.config import get_settings

    settings = get_settings()

    # ragas 0.2.15 creates an internal OpenAI client during metric initialisation
    # that checks OPENAI_API_KEY BEFORE our custom judge LLM is applied.
    # Redirect all ragas-internal OpenAI calls to local Ollama so no real
    # OpenAI key is ever required.
    os.environ.setdefault("OPENAI_API_KEY", settings.llm_api_key)
    os.environ.setdefault("OPENAI_BASE_URL", settings.llm_api_base)

    # Point RAGAS's judge at local Qwen3 8B (Ollama) — no OpenAI key needed.
    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            base_url=settings.llm_api_base,
            api_key=settings.llm_api_key,
            model=settings.llm_model_name,
            temperature=0,
        )
    )

    dataset = Dataset.from_dict(data)
    result = evaluate(
        dataset=dataset,
        metrics=[ContextRecall(), Faithfulness(), AnswerCorrectness()],
        llm=judge_llm,
    )
    scores = result.to_pandas()

    return {
        "recall_at_5":        round(float(scores["context_recall"].mean()), 4),
        "faithfulness":       round(float(scores["faithfulness"].mean()), 4),
        "answer_correctness": round(float(scores["answer_correctness"].mean()), 4),
        "hallucination_rate": _hallucination_rate(scores["faithfulness"].tolist()),
    }


def evaluate_embedding_models(
    embedding_models: list[str],
    eval_set_path: str = "./data/sample_eval_set/eval_questions.json",
    top_k: int = 5,
    results_dir: str = "./results",
) -> dict:
    os.makedirs(results_dir, exist_ok=True)
    eval_set = _load_eval_set(eval_set_path)
    pipeline = RagPipeline()

    rows = []
    for embedding_model in embedding_models:
        data = _run_pipeline_for_model(pipeline, embedding_model, eval_set, top_k)
        scores = _score_with_ragas(data)
        rows.append({"embedding_model": embedding_model, **scores})

    results_df = pd.DataFrame(rows)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    csv_path = os.path.join(results_dir, f"embedding_comparison_{timestamp}.csv")
    results_df.to_csv(csv_path, index=False)

    return {"rows": rows, "report_path": csv_path}
