"""Feature selection and preprocessing, fitted on training rows only.

Call duration is excluded unless a caller asks for it explicitly (experiment 1 only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tabeval.schema import FEATURES, LEAKY_COLUMNS, TARGET, Group, Kind, columns_in
from tabeval.splits import Split


@dataclass(frozen=True)
class FeatureSet:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    binary: tuple[str, ...]
    allow_leaky: bool = False

    def __post_init__(self) -> None:
        leaky = LEAKY_COLUMNS & set(self.all)
        if leaky and not self.allow_leaky:
            raise ValueError(f"leaky columns {sorted(leaky)} need allow_leaky=True (experiment 1 only)")

    @property
    def all(self) -> tuple[str, ...]:
        return self.numeric + self.categorical + self.binary


def select_features(
    groups: set[Group] | None = None,
    drop_groups: set[Group] | None = None,
    drop_columns: set[str] | None = None,
    include_duration: bool = False,
) -> FeatureSet:
    """Choose columns by group, then drop single columns. Leaky columns need include_duration=True."""
    drop = set(drop_groups or ())
    if not include_duration:
        drop.add(Group.LEAKY)
    drop_columns = set(drop_columns or ())
    unknown = drop_columns - {c.name for c in FEATURES}
    if unknown:
        raise ValueError(f"unknown columns to drop: {sorted(unknown)}")
    cols = [c for c in columns_in(groups) if c.group not in drop and c.name not in drop_columns]

    def by_kind(kind: Kind) -> tuple[str, ...]:
        return tuple(c.name for c in cols if c.kind is kind)

    return FeatureSet(
        by_kind(Kind.NUMERIC), by_kind(Kind.CATEGORICAL), by_kind(Kind.BINARY), allow_leaky=include_duration
    )


def build_preprocessor(features: FeatureSet) -> ColumnTransformer:
    """Scale numeric columns, one-hot encode categories, pass binary flags through."""
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(features.numeric)),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(features.categorical)),
            ("binary", "passthrough", list(features.binary)),
        ],
        verbose_feature_names_out=False,
    )


@dataclass(frozen=True)
class PreparedSplit:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    preprocessor: ColumnTransformer


def prepare(df: pd.DataFrame, split: Split, features: FeatureSet) -> PreparedSplit:
    """Fit the preprocessor on the split's training rows, then transform all three parts."""
    columns = list(features.all)
    train, val, test = (df.iloc[idx] for idx in (split.train, split.val, split.test))

    pre = build_preprocessor(features).fit(train[columns])
    return PreparedSplit(
        X_train=pre.transform(train[columns]),
        X_val=pre.transform(val[columns]),
        X_test=pre.transform(test[columns]),
        y_train=train[TARGET].to_numpy(),
        y_val=val[TARGET].to_numpy(),
        y_test=test[TARGET].to_numpy(),
        feature_names=tuple(pre.get_feature_names_out()),
        preprocessor=pre,
    )
