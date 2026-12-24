"""Logistic regression written by hand in NumPy: loss, gradient and the gradient-descent update.

Objective, identical to scikit-learn's L2 LogisticRegression divided by C * n:

    J(w, b) = mean_i[ log(1 + exp(z_i)) - y_i * z_i ] + ||w||^2 / (2 * C * n),   z = X w + b

The first term is binary cross-entropy written in terms of the logit z, which is stable for
large |z| when computed with logaddexp. The intercept b is not penalised. Gradients:

    dJ/dw = X^T (p - y) / n + w / (C * n),    dJ/db = mean(p - y),    p = sigmoid(z)
"""

from __future__ import annotations

import warnings

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def objective(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, C: float) -> float:
    z = X @ w + b
    bce = np.mean(np.logaddexp(0.0, z) - y * z)
    return float(bce + w @ w / (2.0 * C * len(y)))


def gradient(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, C: float) -> tuple[np.ndarray, float]:
    n = len(y)
    residual = (sigmoid(X @ w + b) - y) / n
    return X.T @ residual + w / (C * n), float(residual.sum())


def safe_learning_rate(X: np.ndarray, C: float) -> float:
    """1 / L, where L bounds the gradient's Lipschitz constant; gradient descent cannot diverge at this step.

    sigmoid' <= 1/4, so L <= ||[X, 1]||_2^2 / (4 n) + 1 / (C n).
    """
    n = len(X)
    augmented = np.column_stack([X, np.ones(n)])
    lipschitz = np.linalg.norm(augmented, 2) ** 2 / (4.0 * n) + 1.0 / (C * n)
    return 1.0 / lipschitz


class NumpyLogisticRegression:
    """Full-batch gradient descent. Stops when every gradient component is below tol.

    learning_rate="auto" uses the safe step 1/L; pass a number to study its effect (experiment 4).
    After fit: coef_, intercept_, n_iter_, converged_, diverged_ and loss_history_ (one value per step).
    """

    def __init__(self, C: float = 1.0, learning_rate: float | str = "auto", max_iter: int = 10_000,
                 tol: float = 1e-6) -> None:
        if C <= 0:
            raise ValueError("C must be positive")
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X: np.ndarray, y: np.ndarray) -> NumpyLogisticRegression:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        lr = safe_learning_rate(X, self.C) if self.learning_rate == "auto" else float(self.learning_rate)

        w, b = np.zeros(X.shape[1]), 0.0
        history = [objective(w, b, X, y, self.C)]
        converged = diverged = False
        steps = 0
        for steps in range(1, self.max_iter + 1):
            grad_w, grad_b = gradient(w, b, X, y, self.C)
            if max(np.abs(grad_w).max(initial=0.0), abs(grad_b)) < self.tol:
                converged, steps = True, steps - 1
                break
            w, b = w - lr * grad_w, b - lr * grad_b
            history.append(objective(w, b, X, y, self.C))
            if not np.isfinite(history[-1]):
                diverged = True
                break

        self.coef_, self.intercept_ = w, b
        self.learning_rate_, self.n_iter_ = lr, steps
        self.converged_, self.diverged_ = converged, diverged
        self.loss_history_ = np.array(history)
        if not converged:
            reason = "diverged" if diverged else f"did not converge in {self.max_iter} steps"
            warnings.warn(f"NumpyLogisticRegression {reason} (learning rate {lr:.4g})", RuntimeWarning,
                          stacklevel=2)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)
