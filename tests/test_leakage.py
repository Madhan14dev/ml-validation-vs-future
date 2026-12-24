import numpy as np
import pytest

from tabeval.features import FeatureSet, prepare, select_features
from tabeval.schema import Group
from tabeval.splits import future_split


def test_duration_is_excluded_by_default():
    assert "duration" not in select_features().all
    assert "duration" not in select_features(groups=set(Group)).all


def test_duration_only_with_explicit_opt_in():
    assert "duration" in select_features(include_duration=True).all


def test_feature_set_refuses_duration_without_opt_in():
    with pytest.raises(ValueError, match="leaky"):
        FeatureSet(numeric=("age", "duration"), categorical=(), binary=())


def test_prepared_matrix_has_no_duration(df, split_cfg):
    prepared = prepare(df, future_split(len(df), split_cfg.fractions), select_features())
    assert not any("duration" in name for name in prepared.feature_names)


def test_scaler_is_fitted_on_training_rows_only(df, split_cfg):
    split = future_split(len(df), split_cfg.fractions)
    features = select_features()
    prepared = prepare(df, split, features)
    scaler = prepared.preprocessor.named_transformers_["numeric"]
    train_means = df.iloc[split.train][list(features.numeric)].mean().to_numpy()
    all_means = df[list(features.numeric)].mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, train_means)
    assert not np.allclose(scaler.mean_, all_means)


def test_category_unseen_in_training_is_ignored(df, split_cfg):
    split = future_split(len(df), split_cfg.fractions)
    df = df.copy()
    df.loc[df.index[split.test[0]], "job"] = "never-seen-in-training"
    prepared = prepare(df, split, select_features())
    job_columns = [i for i, n in enumerate(prepared.feature_names) if n.startswith("job_")]
    assert prepared.X_test[0, job_columns].sum() == 0


def test_drop_groups_removes_economic_features():
    features = select_features(drop_groups={Group.ECONOMIC})
    assert not {"euribor3m", "nr_employed", "emp_var_rate"} & set(features.all)
