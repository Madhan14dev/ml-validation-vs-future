"""The interface every model implements, so training and evaluation code treat them alike."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Classifier:
        """Learn from training rows only. Returns self."""
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of yes for each row, as a 1-D array."""
        ...
