"""Learning curves: training and validation average precision as training rows grow.

Each size is a stratified sample of the split's training rows. Preprocessing is fitted on that
sample and the model is tuned on validation rows, as for any other result. Test rows are not used.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from tabeval import plotting, reporting, train
from tabeval.config import load_yaml
from tabeval.experiments.common import MODEL_LABELS, Context, feature_set
from tabeval.features import prepare
from tabeval.schema import TARGET

NAME = "learning_curves"


def run(ctx: Context) -> None:
    cfg = load_yaml(NAME)
    split = ctx.splits[cfg["split"]]
    sizes = sorted({s for s in cfg["train_rows"] if s < len(split.train)} | {len(split.train)})
    y_train = ctx.df[TARGET].to_numpy()[split.train]

    rows = []
    for size in sizes:
        if size == len(split.train):
            subset = split.train
        else:
            subset, _ = train_test_split(split.train, train_size=size, stratify=y_train, random_state=ctx.seed)
        data = prepare(ctx.df, replace(split, train=np.sort(subset)), feature_set({}))
        for name in cfg["models"]:
            tuned = train.tune(name, ctx.grid(name), data.X_train, data.y_train, data.X_val, data.y_val, ctx.seed)
            rows.append(
                {
                    "model": name,
                    "train_rows": size,
                    "train_average_precision": float(
                        average_precision_score(data.y_train, tuned.model.predict_proba(data.X_train))),
                    "val_average_precision": tuned.val_average_precision,
                    "params": json.dumps(tuned.params, sort_keys=True),
                }
            )
    table = pd.DataFrame(rows)
    reporting.write_table(table, ctx.tables_dir / f"{NAME}.csv")
    plot_learning_curves(table, ctx.figures_dir / f"{NAME}.png")


def plot_learning_curves(table: pd.DataFrame, path: Path) -> Path:
    models = [m for m in MODEL_LABELS if m in set(table["model"])]
    plotting.apply_style()
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), sharey=True, squeeze=False)
    series = (("train_average_precision", "Training rows"), ("val_average_precision", "Validation rows"))
    for ax, model in zip(axes[0], models):
        rows = table[table["model"] == model].sort_values("train_rows")
        for colour, (column, label) in zip(plotting.SERIES, series):
            ax.plot(rows["train_rows"], rows[column], color=colour, marker="o", markersize=6, label=label)
        ax.set_xscale("log")
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("Training rows (log scale)")
    axes[0][0].set_ylabel("Average precision")
    axes[0][-1].legend(loc="upper right", frameon=False)
    fig.suptitle("Learning curves on the random split: the gap between the lines is overfitting",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return plotting.save(fig, path)
