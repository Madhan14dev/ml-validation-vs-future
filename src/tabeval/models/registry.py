"""Build any model from its name and settings, so experiments are written as configuration."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

from tabeval.models.base import Classifier
from tabeval.models.baseline import ConstantRate
from tabeval.models.numpy_logreg import NumpyLogisticRegression
from tabeval.models.sklearn_models import sklearn_boosting, sklearn_logreg

BUILDERS: dict[str, Callable[..., Classifier]] = {
    "constant": lambda **_: ConstantRate(),
    "logreg": sklearn_logreg,
    "boosting": sklearn_boosting,
    "numpy_logreg": NumpyLogisticRegression,
}
SEEDED = frozenset({"boosting"})  # models with randomness take the run's seed


def build(name: str, params: dict[str, Any], seed: int) -> Classifier:
    if name not in BUILDERS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(BUILDERS)}")
    extra = {"seed": seed} if name in SEEDED else {}
    return BUILDERS[name](**params, **extra)


def expand_grid(grid: dict[str, list[Any]] | None) -> list[dict[str, Any]]:
    """{"C": [0.1, 1]} -> [{"C": 0.1}, {"C": 1}]. An empty grid is one run with defaults."""
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
