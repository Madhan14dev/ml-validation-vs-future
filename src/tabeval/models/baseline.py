"""The floor any useful model must beat: predict the training yes rate for everyone."""

from __future__ import annotations

import numpy as np


class ConstantRate:
    def __init__(self) -> None:
        self.rate_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ConstantRate:
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.rate_ is None:
            raise RuntimeError("call fit first")
        return np.full(len(X), self.rate_)
