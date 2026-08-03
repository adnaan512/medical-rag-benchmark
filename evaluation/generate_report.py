"""
Turns a raw embedding_comparison_*.csv (produced by ragas_eval.py) into:
  - a markdown table suitable for pasting into the README / paper
  - a grouped bar chart PNG comparing all three models across all four
    metrics
  - one PNG per metric for closer inspection

Usage:
    python -m evaluation.generate_report ./results/embedding_comparison_....csv
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRICS = ["recall_at_5", "faithfulness", "answer_correctness", "hallucination_rate"]
METRIC_LABELS = {
    "recall_at_5": "Recall@5",
    "faithfulness": "Faithfulness",
    "answer_correctness": "Answer Correctness",
    "hallucination_rate": "Hallucination Rate",
}


def _markdown_table(df: pd.DataFrame) -> str:
    header = "| Embedding Model | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + " |"
    sep = "|---" * (len(METRICS) + 1) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        values = " | ".join(f"{row[m]:.3f}" for m in METRICS)
        lines.append(f"| {row['embedding_model']} | {values} |")
    return "\n".join(lines)


def _grouped_bar_chart(df: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(df))
    width = 0.2

    for i, metric in enumerate(METRICS):
        offsets = [xi + i * width for xi in x]
        ax.bar(offsets, df[metric], width=width, label=METRIC_LABELS[metric])

    ax.set_xticks([xi + width * 1.5 for xi in x])
    ax.set_xticklabels(df["embedding_model"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Embedding Model Comparison — Retrieval Quality & Faithfulness")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _per_metric_charts(df: pd.DataFrame, out_dir: str) -> None:
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(df["embedding_model"], df[metric], color="#3b6ea5")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df["embedding_model"], rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{metric}.png"), dpi=150)
        plt.close(fig)


def generate_report(csv_path: str, results_dir: str = "./results") -> dict:
    df = pd.read_csv(csv_path)
    charts_dir = os.path.join(results_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    combined_chart = os.path.join(charts_dir, "comparison_all_metrics.png")
    _grouped_bar_chart(df, combined_chart)
    _per_metric_charts(df, charts_dir)

    md_table = _markdown_table(df)
    md_path = os.path.join(results_dir, "evaluation_report.md")
    with open(md_path, "w") as f:
        f.write("# Embedding Model Comparison Report\n\n")
        f.write(f"Source data: `{csv_path}`\n\n")
        f.write(md_table)
        f.write("\n\n![Comparison](charts/comparison_all_metrics.png)\n")

    return {"markdown": md_path, "charts_dir": charts_dir, "combined_chart": combined_chart}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m evaluation.generate_report <csv_path>")
    paths = generate_report(sys.argv[1])
    print(paths)
