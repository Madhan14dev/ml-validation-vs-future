import numpy as np
import pytest

from tabeval.features import prepare, select_features
from tabeval.models import ConstantRate, NumpyLogisticRegression, sklearn_logreg
from tabeval.models.numpy_logreg import gradient, objective
from tabeval.splits import future_split


def numerical_gradient(w, b, X, y, C, eps=1e-6):
    """Central differences on every weight and the intercept."""
    grad_w = np.empty_like(w)
    for j in range(len(w)):
        step = np.zeros_like(w)
        step[j] = eps
        grad_w[j] = (objective(w + step, b, X, y, C) - objective(w - step, b, X, y, C)) / (2 * eps)
    grad_b = (objective(w, b + eps, X, y, C) - objective(w, b - eps, X, y, C)) / (2 * eps)
    return grad_w, grad_b


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
def test_gradient_matches_numerical_gradient(C):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (rng.random(60) < 0.3).astype(float)
    w, b = rng.normal(size=5), 0.3

    grad_w, grad_b = gradient(w, b, X, y, C)
    num_w, num_b = numerical_gradient(w, b, X, y, C)
    np.testing.assert_allclose(grad_w, num_w, rtol=1e-6, atol=1e-9)
    assert grad_b == pytest.approx(num_b, rel=1e-6, abs=1e-9)


def test_objective_is_stable_for_large_logits():
    X = np.array([[1000.0], [-1000.0]])
    y = np.array([1.0, 0.0])
    assert np.isfinite(objective(np.array([1.0]), 0.0, X, y, C=1.0))


@pytest.fixture(scope="module")
def prepared(df, split_cfg):
    return prepare(df, future_split(len(df), split_cfg.fractions), select_features())


@pytest.mark.parametrize("C", [0.1, 1.0])
def test_predictions_match_sklearn_at_same_regularisation(prepared, C):
    ours = NumpyLogisticRegression(C=C, max_iter=200_000, tol=1e-8).fit(prepared.X_train, prepared.y_train)
    ref = sklearn_logreg(C=C, max_iter=10_000, tol=1e-10).fit(prepared.X_train, prepared.y_train)

    assert ours.converged_
    np.testing.assert_allclose(ours.predict_proba(prepared.X_test), ref.predict_proba(prepared.X_test), atol=1e-5)
    np.testing.assert_allclose(ours.coef_, ref.estimator.coef_.ravel(), atol=1e-3)


def test_safe_learning_rate_never_increases_the_loss(prepared):
    model = NumpyLogisticRegression(C=1.0, max_iter=500, tol=0.0)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        model.fit(prepared.X_train, prepared.y_train)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_too_high_learning_rate_is_reported_not_hidden(prepared):
    model = NumpyLogisticRegression(C=1.0, learning_rate=1e4, max_iter=200)
    with pytest.warns(RuntimeWarning):
        model.fit(prepared.X_train, prepared.y_train)
    assert not model.converged_


def test_constant_rate_predicts_training_yes_rate():
    model = ConstantRate().fit(np.zeros((4, 2)), np.array([1, 0, 0, 0]))
    np.testing.assert_array_equal(model.predict_proba(np.zeros((3, 2))), [0.25, 0.25, 0.25])
