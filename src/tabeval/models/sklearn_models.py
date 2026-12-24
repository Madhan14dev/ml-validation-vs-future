"""scikit-learn models behind the shared interface (predict_proba returns P(yes) as 1-D)."""

from __future__ import annotations

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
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


def sklearn_boosting(
    learning_rate: float = 0.1,
    max_iter: int = 100,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    seed: int = 0,
) -> SklearnClassifier:
    """Histogram gradient boosting, the strong conventional opponent.

    Internal early stopping is off: validation rows are reserved for tuning, so the number of
    trees is a tuned setting rather than chosen on a hidden split of the training rows.
    """
    return SklearnClassifier(
        HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            early_stopping=False,
            random_state=seed,
        )
    )
