"""Export descriptive tables and publication-ready figures from PostgreSQL."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .database import benchmark_training_frame, query_frame
from .dataset import BENCHMARK_FIELDS
from .sources import write_json


def run_eda(conn, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    annual = query_frame(conn, """SELECT fiscal_year, source_status, count(*) AS n
        FROM historical.annual_labeled_records GROUP BY fiscal_year, source_status ORDER BY fiscal_year""")
    coverage = annual.pivot(index="fiscal_year", columns="source_status", values="n").fillna(0)
    coverage.to_csv(output_dir / "eda_annual_label_counts.csv")
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    coverage.plot.bar(stacked=True, ax=ax, color=["#3478ad", "#b84a48"])
    ax.set(title="Annual CSV coverage by company-level outcome", xlabel="Fiscal year", ylabel="Company-year observations")
    ax.legend(title="Source company label")
    fig.savefig(figures / "annual_coverage.png", dpi=180)
    plt.close(fig)

    benchmark = benchmark_training_frame(conn)
    summary = benchmark.groupby(["source_split", "source_status"]).size().unstack(fill_value=0).reindex(["train", "validation", "test"])
    summary.to_csv(output_dir / "eda_benchmark_label_counts.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    (summary.div(summary.sum(axis=1), axis=0) * 100).plot.bar(stacked=True, ax=ax, color=["#3478ad", "#b84a48"], rot=0)
    for pos, split in enumerate(summary.index):
        ax.text(pos, 102, f"n={summary.loc[split].sum():,}", ha="center", fontsize=9)
    ax.set(title="Released benchmark class imbalance", xlabel="Source partition", ylabel="Samples (%)", ylim=(0, 113))
    ax.legend(title="Source sample label", loc="center right")
    fig.savefig(figures / "benchmark_class_balance.png", dpi=180)
    plt.close(fig)

    fields = [f"3_{name}" for name in BENCHMARK_FIELDS]
    descriptions = benchmark.groupby("source_status")[fields].agg(["count", "mean", "median", "std", "min", "max"])
    descriptions.to_csv(output_dir / "eda_window3_descriptive_statistics.csv")
    selected = ["total_assets", "total_revenue", "net_income", "total_long_term_debt"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), constrained_layout=True)
    for ax, name in zip(axes, selected):
        groups = [benchmark.loc[benchmark.source_status.eq(label), f"3_{name}"].dropna().to_numpy(dtype=float) for label in ["alive", "failed"]]
        groups = [np.sign(v) * np.log1p(np.abs(v)) for v in groups]
        ax.boxplot(groups, labels=["Alive", "Failed"], showfliers=False)
        ax.set(title=name.replace("_", " ").title(), ylabel="Signed log1p(source value)")
    fig.suptitle("Released benchmark, source window position 3")
    fig.savefig(figures / "benchmark_financial_distributions.png", dpi=180)
    plt.close(fig)

    # Restrict feature-correlation exploration to training samples.
    corr = benchmark.loc[benchmark.source_split.eq("train"), fields].corr()
    corr.to_csv(output_dir / "eda_training_correlations.csv")
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [name.replace("3_", "", 1).replace("_", " ") for name in fields]
    ax.set(xticks=range(len(fields)), yticks=range(len(fields)), xticklabels=labels, yticklabels=labels,
           title="Training-only feature correlations, source window position 3")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.75)
    fig.savefig(figures / "training_correlations.png", dpi=180)
    plt.close(fig)
    result = {"annual_company_years": int(annual.n.sum()), "benchmark_samples": len(benchmark),
              "benchmark_features": 54, "figure_count": 4,
              "notes": ["Annual failed labels are company-level, not bankruptcy events in each year.",
                        "Financial values retain source units; absolute dollar scales have not been independently verified.",
                        "Window positions are preserved without inventing calendar dates.",
                        "No anonymous identifiers are reconciled to Yahoo Finance or SEC companies."]}
    write_json(output_dir / "eda_summary.json", result)
    return result
