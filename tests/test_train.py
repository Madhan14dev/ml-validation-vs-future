from dataclasses import replace

import numpy as np
import pytest

from tabeval import train
from tabeval.features import prepare, select_features
from tabeval.models import build, expand_grid
from tabeval.splits import future_split

GRID = {"C": [0.01, 0.1, 1.0]}


@pytest.fixture(scope="module")
def data(df, split_cfg):
    return prepare(df, future_split(len(df), split_cfg.fractions), select_features())


def test_test_rows_cannot_change_any_choice(data):
    rng = np.random.default_rng(0)
    scrambled = replace(data, X_test=rng.normal(size=data.X_test.shape), y_test=rng.integers(0, 2, len(data.y_test)))
    a, b = train.run("logreg", GRID, data, seed=0), train.run("logreg", GRID, scrambled, seed=0)
    assert a.tuned.params == b.tuned.params
    assert a.tuned.val_average_precision == b.tuned.val_average_precision


def test_tune_keeps_the_best_validation_setting(data):
    tuned = train.tune("logreg", GRID, data.X_train, data.y_train, data.X_val, data.y_val, seed=0)
    best_row = tuned.table.loc[tuned.table["val_average_precision"].idxmax()]
    assert tuned.params == {"C": best_row["C"]}
    assert len(tuned.table) == len(GRID["C"])


def test_registry_builds_every_model_and_rejects_unknown_names():
    for name in ("constant", "logreg", "boosting", "numpy_logreg"):
        assert hasattr(build(name, {}, seed=0), "predict_proba")
    with pytest.raises(KeyError, match="unknown model"):
        build("forest", {}, seed=0)


def test_expand_grid():
    assert expand_grid({}) == [{}]
    assert expand_grid({"b": [1, 2], "a": [0]}) == [{"a": 0, "b": 1}, {"a": 0, "b": 2}]


def test_drop_columns_removes_month_only():
    features = select_features(drop_columns={"month"})
    assert "month" not in features.all
    assert "day_of_week" in features.all


def test_drop_columns_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown columns"):
        select_features(drop_columns={"montth"})
