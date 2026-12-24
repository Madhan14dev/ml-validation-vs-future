"""Classifiers sharing one interface: fit(X, y) and predict_proba(X) -> P(yes) as a 1-D array."""

from tabeval.models.base import Classifier
from tabeval.models.baseline import ConstantRate
from tabeval.models.numpy_logreg import NumpyLogisticRegression
from tabeval.models.sklearn_models import SklearnClassifier, sklearn_logreg

__all__ = ["Classifier", "ConstantRate", "NumpyLogisticRegression", "SklearnClassifier", "sklearn_logreg"]
