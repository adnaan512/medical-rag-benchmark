"""
End-to-end experiment runner.

Ingests every PDF in a source directory once per embedding model (each
model gets its own Qdrant collection, see app/services/vector_store.py),
then runs the RAGAS evaluation harness against a fixed evaluation set and
generates the comparison report (CSV + plots).

Usage:
    python -m evaluation.run_experiment \
        --pdf-dir ./data/papers \
        --eval-set ./data/sample_eval_set/eval_questions.json \
        --top-k 5
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.core.rag_pipeline import RagPipeline  # noqa: E402

EMBEDDING_MODELS = [
    "BAAI/bge-large-en-v1.5",
    "intfloat/e5-large-v2",
    "all-MiniLM-L6-v2",
]


def ingest_corpus(pdf_dir: str, embedding_models: list[str]) -> None:
    pipeline = RagPipeline()
    pdf_paths = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {pdf_dir}")

    for model in embedding_models:
        print(f"\n=== Indexing {len(pdf_paths)} PDFs with {model} ===")
        for path in pdf_paths:
            filename = os.path.basename(path)
            result = pipeline.ingest(path, filename=filename, embedding_model=model)
            print(f"  {filename}: {result.num_chunks} chunks -> {result.collection}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", default="./data/papers")
    parser.add_argument("--eval-set", default="./data/sample_eval_set/eval_questions.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--models", nargs="+", default=EMBEDDING_MODELS)
    parser.add_argument("--skip-ingest", action="store_true", help="Reuse an already-populated index")
    args = parser.parse_args()

    if not args.skip_ingest:
        ingest_corpus(args.pdf_dir, args.models)

    from evaluation.ragas_eval import evaluate_embedding_models

    print("\n=== Running RAGAS evaluation ===")
    results = evaluate_embedding_models(
        embedding_models=args.models, eval_set_path=args.eval_set, top_k=args.top_k
    )
    print(f"\nSaved raw results to {results['report_path']}")

    from evaluation.generate_report import generate_report

    report_paths = generate_report(results["report_path"])
    print(f"Report written to: {report_paths['markdown']}")
    print(f"Charts written to: {report_paths['charts_dir']}")


if __name__ == "__main__":
    main()
