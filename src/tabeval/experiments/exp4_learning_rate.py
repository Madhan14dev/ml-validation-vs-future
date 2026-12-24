"""Experiment 4: vary the NumPy model's learning rate. Prediction: too low is slow, too high diverges.

Also a one-off parity check: the NumPy model against scikit-learn on the real training rows,
compared on validation rows (test rows are not needed to check an implementation).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from tabeval import plotting, reporting
from tabeval.config import load_yaml
from tabeval.experiments.common import Context, feature_set
from tabeval.features import prepare
from tabeval.models import NumpyLogisticRegression, sklearn_logreg
from tabeval.models.numpy_logreg import safe_learning_rate

NAME = "exp4_learning_rate"


def run(ctx: Context) -> None:
    cfg = load_yaml(NAME)
    data = prepare(ctx.df, ctx.splits[cfg["split"]], feature_set({}))

    sweep, histories = learning_rate_sweep(data.X_train, data.y_train, data.X_val, data.y_val,
                                           C=float(cfg["C"]), steps=int(cfg["steps"]),
                                           multipliers=[float(m) for m in cfg["multipliers"]])
    reporting.write_table(sweep, ctx.tables_dir / f"{NAME}.csv")
    plot_loss_curves(histories, sweep, ctx.figures_dir / f"{NAME}.png")

    parity = parity_check(data.X_train, data.y_train, data.X_val, **cfg["parity"])
    reporting.write_table(parity, ctx.tables_dir / f"{NAME}_numpy_parity.csv")


def learning_rate_sweep(X_train, y_train, X_val, y_val, C: float, steps: int, multipliers: list[float]):
    """Fit with each multiple of the safe step for a fixed number of steps."""
    safe = safe_learning_rate(X_train, C)
    rows, histories = [], {}
    for m in multipliers:
        model = NumpyLogisticRegression(C=C, learning_rate=m * safe, max_iter=steps, tol=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # not converging is the point; it is recorded
            model.fit(X_train, y_train)
        history = model.loss_history_
        histories[m] = history
        p_val = model.predict_proba(X_val)
        finite = bool(np.all(np.isfinite(p_val)))
        rows.append(
            {
                "multiplier": m,
                "learning_rate": m * safe,
                "steps": model.n_iter_,
                "diverged": model.diverged_,
                "steps_where_loss_rose": int(np.sum(np.diff(history) > 0)),
                "final_objective": float(history[-1]),
                "min_objective": float(np.nanmin(history)),
                "val_average_precision": float(average_precision_score(y_val, p_val)) if finite else np.nan,
                "val_log_loss": float(log_loss(y_val, p_val)) if finite else np.nan,
            }
        )
    return pd.DataFrame(rows), histories


def parity_check(X_train, y_train, X_val, C: float, max_iter: int, tol: float) -> pd.DataFrame:
    ours = NumpyLogisticRegression(C=C, max_iter=max_iter, tol=tol).fit(X_train, y_train)
    ref = sklearn_logreg(C=C, max_iter=10_000, tol=1e-10).fit(X_train, y_train)
    return pd.DataFrame(
        [
            {
                "C": C,
                "numpy_steps": ours.n_iter_,
                "numpy_converged": ours.converged_,
                "max_abs_probability_difference": float(np.abs(ours.predict_proba(X_val)
                                                               - ref.predict_proba(X_val)).max()),
                "max_abs_coefficient_difference": float(np.abs(ours.coef_ - ref.estimator.coef_.ravel()).max()),
            }
        ]
    )


def plot_loss_curves(histories: dict[float, np.ndarray], sweep: pd.DataFrame, path: Path) -> Path:
    """Small multiples, one panel per learning rate, on shared axes.

    The dashed line is the lowest objective any run reached, so each panel shows how far short it falls.
    """
    plotting.apply_style()
    cols = 3
    rows = int(np.ceil(len(histories) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.6 * rows), sharex=True, sharey=True,
                             squeeze=False)
    best = min(float(np.nanmin(h)) for h in histories.values())
    rose = sweep.set_index("multiplier")["steps_where_loss_rose"]
    for ax, (m, history) in zip(axes.flat, sorted(histories.items())):
        ax.plot(np.arange(len(history)), history, color=plotting.SERIES[0], linewidth=1.2)
        ax.axhline(best, color=plotting.TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_title(f"{m:g}× safe step: loss rose on {rose[m]} steps", fontsize=9)
        ax.set_yscale("log")
    for ax in axes.flat[len(histories):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Gradient-descent step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training objective")
    fig.suptitle("NumPy logistic regression: learning rate as a multiple of the safe step 1/L "
                 "(dashed: lowest loss reached)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return plotting.save(fig, path)
