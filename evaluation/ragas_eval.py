"""
RAGAS evaluation harness.

For each embedding model under test, this module:
  1. Runs every question in the evaluation set through the live RAG
     pipeline (retrieval + Qwen 3 8B Instruct generation).
  2. Assembles a RAGAS-compatible dataset (question, answer, retrieved
     contexts, ground-truth reference answer).
  3. Scores the run with four metrics:
       - Recall@5              -> RAGAS `context_recall` at k=5
       - Faithfulness          -> RAGAS `faithfulness`
       - Answer Correctness    -> RAGAS `answer_correctness`
       - Hallucination Rate    -> 1 - faithfulness (unsupported-claim rate;
                                   see note in `_hallucination_rate`)

The eval set format (JSON) is a list of objects:
    {
      "question": "...",
      "ground_truth": "...",       # reference answer written by a human
      "reference_context": "..."   # (optional) ideal passage, for context_recall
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
    """RAGAS' `faithfulness` metric is the fraction of claims in the
    generated answer that ARE supported by the retrieved context. Its
    complement is a direct, well-established proxy for the hallucination
    rate (fraction of unsupported claims), so we derive it rather than
    re-implementing a second NLI-based checker."""
    if not faithfulness_scores:
        return float("nan")
    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
    return round(1 - avg_faithfulness, 4)


def _run_pipeline_for_model(
    pipeline: RagPipeline, embedding_model: str, eval_set: list[dict], top_k: int
) -> pd.DataFrame:
    rows = []
    for item in eval_set:
        question = item["question"]
        result = pipeline.query(question, embedding_model=embedding_model, top_k=top_k)
        rows.append(
            {
                "question": question,
                "answer": result.answer,
                "contexts": [c.text for c in result.citations],
                "ground_truth": item.get("ground_truth", ""),
                "reference": item.get("ground_truth", ""),
            }
        )
    return pd.DataFrame(rows)


def _score_with_ragas(df: pd.DataFrame) -> dict:
    """Runs the RAGAS metric suite. Import is local so the rest of the
    application does not require RAGAS/its LLM-judge dependencies unless
    an evaluation run is actually requested."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_correctness, context_recall, faithfulness

    dataset = Dataset.from_pandas(df)
    result = evaluate(
        dataset,
        metrics=[context_recall, faithfulness, answer_correctness],
    )
    scores = result.to_pandas()

    return {
        "recall_at_5": round(float(scores["context_recall"].mean()), 4),
        "faithfulness": round(float(scores["faithfulness"].mean()), 4),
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
        df = _run_pipeline_for_model(pipeline, embedding_model, eval_set, top_k)
        scores = _score_with_ragas(df)
        rows.append({"embedding_model": embedding_model, **scores})

    results_df = pd.DataFrame(rows)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    csv_path = os.path.join(results_dir, f"embedding_comparison_{timestamp}.csv")
    results_df.to_csv(csv_path, index=False)

    return {"rows": rows, "report_path": csv_path}
