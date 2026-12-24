import numpy as np
import pytest

from tabeval.evaluate import METRICS, bootstrap_interval, capture_at, evaluate, score


def test_constant_scores_capture_the_random_calling_share():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    assert capture_at(y, np.full(10, 0.3), fraction=0.2) == pytest.approx(0.2)


def test_perfect_ranking_captures_every_yes_that_fits():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    assert capture_at(y, p, fraction=0.2) == pytest.approx(1.0)


def test_ties_at_the_cutoff_share_the_remaining_calls():
    # 10 rows, 2 calls. One row scores above the cut-off; three are tied for the last call.
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    # top row: 1 yes. Tied rows hold 1 yes among 3 for 1 remaining call: expected 1/3.
    assert capture_at(y, p, fraction=0.2) == pytest.approx((1 + 1 / 3) / 3)


def test_score_returns_every_metric():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.2).astype(int)
    result = score(y, rng.random(200))
    assert set(result) == set(METRICS)
    assert all(np.isfinite(v) for v in result.values())


def test_bootstrap_interval_brackets_the_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(int)
    p = np.clip(0.2 + 0.3 * (y - 0.2) + rng.normal(0, 0.2, 500), 0.01, 0.99)
    metric = METRICS["roc_auc"]
    low, high = bootstrap_interval(y, p, metric, n_boot=200, seed=3)
    assert low <= metric(y, p) <= high
    assert (low, high) == bootstrap_interval(y, p, metric, n_boot=200, seed=3)


def test_evaluate_table_has_one_row_per_metric():
    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.3).astype(int)
    table = evaluate(y, rng.random(300), n_boot=50)
    assert list(table["metric"]) == list(METRICS)
    assert (table["low"] <= table["high"]).all()
