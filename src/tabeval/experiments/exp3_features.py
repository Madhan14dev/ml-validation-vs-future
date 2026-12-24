"""Experiment 3: remove economic features, then month, on the future split and the rolling windows.

Prediction: some of the future-split failure comes from inputs outside the training range.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabeval import plotting, reporting
from tabeval.config import load_yaml
from tabeval.experiments.common import MODEL_LABELS, Context, evaluate_setting, feature_set

NAME = "exp3_features"
FEATURE_LABELS = {
    "all": "All features",
    "no_economic": "Economic removed",
    "no_economic_no_month": "Economic and month removed",
}


def run(ctx: Context) -> pd.DataFrame:
    cfg = load_yaml(NAME)
    feature_sets = {label: feature_set(spec) for label, spec in cfg["feature_sets"].items()}
    frames = [
        evaluate_setting(ctx, NAME, ctx.splits[split], label, fs, cfg["models"], intervals=True)
        for split in cfg["splits"]
        for label, fs in feature_sets.items()
    ]
    if cfg.get("rolling"):
        frames += [
            evaluate_setting(ctx, NAME, window, label, fs, cfg["models"], intervals=False)
            for window in ctx.rolling()
            for label, fs in feature_sets.items()
        ]
    results = pd.concat(frames, ignore_index=True)

    rolling = results[results["split"].str.startswith("rolling_")]
    if not rolling.empty:
        reporting.write_table(rolling_summary(rolling), ctx.tables_dir / f"{NAME}_rolling_summary.csv")
        plot_rolling(rolling, ctx.figures_dir / f"{NAME}_rolling.png")
    return results


def rolling_summary(rolling: pd.DataFrame) -> pd.DataFrame:
    """Mean and range across windows of ROC AUC and average precision, per feature set and model."""
    kept = rolling[rolling["metric"].isin(["roc_auc", "average_precision"])]
    return (
        kept.groupby(["features", "model", "metric"], sort=False)["value"]
        .agg(windows="size", mean="mean", min="min", max="max")
        .round(4)
        .reset_index()
    )


def plot_rolling(rolling: pd.DataFrame, path: Path) -> Path:
    """Small multiples, one per model: ROC AUC in each window, one line per feature set."""
    auc = rolling[(rolling["metric"] == "roc_auc") & (rolling["model"] != "constant")].copy()
    auc["window"] = auc["split"].str.removeprefix("rolling_").astype(int)
    models = [m for m in MODEL_LABELS if m in set(auc["model"])]
    labels = [f for f in FEATURE_LABELS if f in set(auc["features"])]

    plotting.apply_style()
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for colour, label in zip(plotting.SERIES, labels):
            rows = auc[(auc["model"] == model) & (auc["features"] == label)].sort_values("window")
            ax.plot(rows["window"], rows["value"], color=colour, marker="o", markersize=6,
                    label=FEATURE_LABELS[label])
        ax.axhline(0.5, color=plotting.TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("Rolling window (each trains on all earlier rows)")
        ax.set_xticks(np.arange(1, auc["window"].max() + 1))
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Test ROC AUC (0.5 = random guessing)")
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Removing inputs that drift: ROC AUC across six rolling windows",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, legend_labels, loc="lower center", ncol=len(labels), frameon=False)
    return plotting.save(fig, path)
