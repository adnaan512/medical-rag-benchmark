# Embedding Model Comparison Report (ILLUSTRATIVE — placeholder data)

> ⚠️ **This file was generated from hand-written placeholder numbers**
> (`embedding_comparison_ILLUSTRATIVE.csv`), not a real RAGAS run, because
> this environment has no internet/GPU access to download the embedding
> models, Qwen 3 8B Instruct, or call RAGAS's LLM judge. It exists to show
> the exact report format `evaluation/generate_report.py` produces. Run
> `python -m evaluation.run_experiment` on a real corpus to replace it
> with genuine results.

Source data: `./results/embedding_comparison_ILLUSTRATIVE.csv`

| Embedding Model | Recall@5 | Faithfulness | Answer Correctness | Hallucination Rate |
|---|---|---|---|---|
| BAAI/bge-large-en-v1.5 | 0.870 | 0.910 | 0.830 | 0.090 |
| intfloat/e5-large-v2 | 0.840 | 0.890 | 0.800 | 0.110 |
| all-MiniLM-L6-v2 | 0.710 | 0.820 | 0.680 | 0.180 |

![Comparison](charts/comparison_all_metrics.png)
