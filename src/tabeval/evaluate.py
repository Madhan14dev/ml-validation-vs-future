"""Shared metrics and bootstrap intervals. Every model is scored by the same functions.

Average precision is the primary metric. It depends on the yes rate, so compare it only
within the same test period.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def capture_at(y: np.ndarray, p: np.ndarray, fraction: float = 0.2) -> float:
    """Share of all yes customers reached by calling the top `fraction` of customers by score.

    Customers tied at the cut-off share the remaining calls equally, so tied scores earn the
    expected value of a random choice among them. A constant score therefore gives exactly
    `fraction`, the same as random calling.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if y.sum() == 0:
        raise ValueError("no yes customers to capture")
    calls = fraction * len(y)
    cutoff = np.sort(p)[::-1][int(np.ceil(calls)) - 1]
    above, tied = p > cutoff, p == cutoff
    remaining = calls - above.sum()
    captured = y[above].sum() + y[tied].sum() * remaining / tied.sum()
    return float(captured / y.sum())


METRICS: dict[str, Metric] = {
    "average_precision": average_precision_score,
    "roc_auc": roc_auc_score,
    "log_loss": log_loss,
    "brier": brier_score_loss,
    "capture_top20": capture_at,
}


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {name: float(metric(y, p)) for name, metric in METRICS.items()}


def bootstrap_interval(
    y: np.ndarray,
    p: np.ndarray,
    metric: Metric,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval, resampling yes and no rows separately.

    Stratifying keeps the test yes rate fixed, so every resample contains both classes and
    average precision stays comparable across resamples.
    """
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        values[i] = metric(y[idx], p[idx])
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def evaluate(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Every metric with its 95% bootstrap interval, one row per metric."""
    rows = []
    for name, metric in METRICS.items():
        low, high = bootstrap_interval(y, p, metric, n_boot=n_boot, seed=seed)
        rows.append({"metric": name, "value": float(metric(y, p)), "low": low, "high": high})
    return pd.DataFrame(rows)
