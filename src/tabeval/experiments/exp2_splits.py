"""Experiment 2: random split against future split. Prediction: the random split hides a severe failure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabeval import plotting
from tabeval.config import load_yaml
from tabeval.experiments.common import MODEL_LABELS, Context, evaluate_setting, feature_set

NAME = "exp2_splits"
SPLIT_LABELS = {"random": "Random split", "future": "Future split"}


def run(ctx: Context) -> pd.DataFrame:
    cfg = load_yaml(NAME)
    results = pd.concat(
        [
            evaluate_setting(ctx, NAME, ctx.splits[split], label, feature_set(spec), cfg["models"], intervals=True)
            for split in cfg["splits"]
            for label, spec in cfg["feature_sets"].items()
        ],
        ignore_index=True,
    )
    plot_headline(results, ctx.figures_dir / "exp2_random_vs_future.png")
    return results


def plot_headline(results: pd.DataFrame, path: Path) -> Path:
    """ROC AUC with 95% intervals: each model on the random and the future split."""
    auc = results[(results["metric"] == "roc_auc") & (results["model"] != "constant")]
    models = [m for m in MODEL_LABELS if m in set(auc["model"])]
    splits = [s for s in SPLIT_LABELS if s in set(auc["split"])]

    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.8 * len(models)))
    offsets = np.linspace(-0.15, 0.15, len(splits))
    for colour, offset, split in zip(plotting.SERIES, offsets, splits):
        rows = auc[auc["split"] == split].set_index("model").loc[models]
        y = np.arange(len(models)) + offset
        ax.errorbar(rows["value"], y, xerr=[rows["value"] - rows["low"], rows["high"] - rows["value"]],
                    fmt="o", markersize=8, color=colour, ecolor=colour, elinewidth=2, capsize=0,
                    label=SPLIT_LABELS[split])
        for value, yy in zip(rows["value"], y):
            ax.annotate(f"{value:.3f}", (value, yy), xytext=(0, 9), textcoords="offset points",
                        ha="center", color=plotting.TEXT_PRIMARY, fontsize=8)
    ax.axvline(0.5, color=plotting.TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate("0.5 = random guessing", (0.5, len(models) - 0.5), xytext=(4, 0), textcoords="offset points",
                color=plotting.TEXT_SECONDARY, va="center")
    ax.set_yticks(np.arange(len(models)), [MODEL_LABELS[m] for m in models])
    ax.set_ylim(-0.6, len(models) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("ROC AUC on held-out test calls (95% bootstrap interval), call duration excluded")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("The same models, tested on random calls and on later calls")
    return plotting.save(fig, path)
