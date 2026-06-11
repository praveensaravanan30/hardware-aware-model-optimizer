#!/usr/bin/env python3
"""Generate a markdown benchmark table from a results CSV.

Usage
-----
    python scripts/generate_report.py results/benchmark_mobilenet_v3_small_2026-06-11.csv
    python scripts/generate_report.py results/  # picks the most recent CSV
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def find_latest_csv(directory: Path) -> Path:
    csvs = sorted(directory.glob("benchmark_*.csv"), key=lambda p: p.stat().st_mtime)
    if not csvs:
        raise FileNotFoundError(f"No benchmark CSVs found in {directory}")
    return csvs[-1]


def load_results(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def render_markdown_table(df: pd.DataFrame) -> str:
    """Render a GitHub-flavored markdown table with a speedup column."""
    # Compute speedup relative to fp32 baseline per model
    df = df.copy()
    baselines = (
        df[df["mode"].str.startswith("fp32")]
        .set_index("model")["latency_ms (median)"]
    )
    def _speedup(row: pd.Series) -> str:
        base = baselines.get(row["model"])
        if base and base > 0 and row["latency_ms (median)"] > 0:
            return f"{base / row['latency_ms (median)']:.2f}x"
        return "—"

    df["speedup vs fp32"] = df.apply(_speedup, axis=1)

    cols = [
        "model",
        "mode",
        "hardware",
        "latency_ms (median)",
        "latency_ms (p95)",
        "throughput_fps (b=1)",
        "throughput_fps (b=8)",
        "size_mb",
        "sparsity_%",
        "speedup vs fp32",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].to_markdown(index=False)


def render_chart(df: pd.DataFrame, output_dir: Path) -> Path | None:
    """Save a bar chart of latency by mode."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Hardware-Aware Model Optimizer — Benchmark Results", fontsize=13)

        for ax, metric, label in zip(
            axes,
            ["latency_ms (median)", "size_mb"],
            ["Latency (ms, median)", "Model Size (MB)"],
        ):
            for model_name, grp in df.groupby("model"):
                ax.bar(grp["mode"], grp[metric], label=model_name, alpha=0.8)
            ax.set_ylabel(label)
            ax.set_xlabel("Optimization Mode")
            ax.tick_params(axis="x", rotation=30)
            ax.legend()

        plt.tight_layout()
        chart_path = output_dir / "benchmark_chart.png"
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return chart_path
    except Exception as exc:
        print(f"[chart] skipped: {exc}")
        return None


def main() -> None:
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        csv_path = find_latest_csv(target) if target.is_dir() else target
    else:
        csv_path = find_latest_csv(RESULTS_DIR)

    print(f"Loading: {csv_path}")
    df = load_results(csv_path)

    md = render_markdown_table(df)
    print("\n--- Markdown Table ---\n")
    print(md)

    md_path = csv_path.with_suffix(".md")
    md_path.write_text(md + "\n")
    print(f"\nMarkdown saved → {md_path}")

    chart = render_chart(df, csv_path.parent)
    if chart:
        print(f"Chart saved    → {chart}")


if __name__ == "__main__":
    main()
