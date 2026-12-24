"""The single path from prepared data to a test score.

1. tune(): fit every grid setting on training rows, score it on validation rows only.
2. run(): keep the setting with the best validation average precision and score test rows once.

tune() never receives test rows, so test data cannot influence any choice. The final model is the
one fitted on training rows during tuning; it is not refitted on validation rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from tabeval.features import PreparedSplit
from tabeval.models import Classifier, build, expand_grid


@dataclass(frozen=True)
class Tuned:
    model: Classifier
    params: dict[str, Any]
    val_average_precision: float
    table: pd.DataFrame            # one row per grid setting with its validation score


@dataclass(frozen=True)
class ModelRun:
    name: str
    tuned: Tuned
    test_proba: np.ndarray


def tune(
    name: str,
    grid: dict[str, list[Any]] | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Tuned:
    """Fit each setting on training rows; keep the best by validation average precision.

    Ties keep the earlier setting in grid order.
    """
    rows, fitted = [], []
    for params in expand_grid(grid):
        model = build(name, params, seed).fit(X_train, y_train)
        val_ap = float(average_precision_score(y_val, model.predict_proba(X_val)))
        rows.append({**params, "val_average_precision": val_ap})
        fitted.append((model, params))
    table = pd.DataFrame(rows)
    best = int(table["val_average_precision"].to_numpy().argmax())  # first maximum wins ties
    model, params = fitted[best]
    return Tuned(model, params, rows[best]["val_average_precision"], table)


def run(name: str, grid: dict[str, list[Any]] | None, data: PreparedSplit, seed: int) -> ModelRun:
    tuned = tune(name, grid, data.X_train, data.y_train, data.X_val, data.y_val, seed)
    return ModelRun(name, tuned, tuned.model.predict_proba(data.X_test))
