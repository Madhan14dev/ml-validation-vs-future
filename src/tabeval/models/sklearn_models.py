"""scikit-learn models behind the shared interface (predict_proba returns P(yes) as 1-D)."""

from __future__ import annotations

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression


class SklearnClassifier:
    def __init__(self, estimator: ClassifierMixin) -> None:
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray) -> SklearnClassifier:
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        classes = list(self.estimator.classes_)
        return self.estimator.predict_proba(X)[:, classes.index(1)]


def sklearn_logreg(C: float = 1.0, max_iter: int = 1000, tol: float = 1e-4) -> SklearnClassifier:
    """L2 logistic regression (lbfgs), the simple baseline and the NumPy model's reference."""
    return SklearnClassifier(LogisticRegression(C=C, max_iter=max_iter, tol=tol))
