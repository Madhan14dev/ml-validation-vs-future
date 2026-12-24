"""What every experiment shares: its inputs (Context) and one scoring path (evaluate_setting)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tabeval import train
from tabeval.evaluate import evaluate, score
from tabeval.features import FeatureSet, prepare, select_features
from tabeval.schema import Group
from tabeval.splits import Split


@dataclass(frozen=True)
class Context:
    df: pd.DataFrame
    splits: dict[str, Split]
    models: dict[str, Any]          # configs/models.yaml
    seed: int
    n_boot: int
    tables_dir: Path
    figures_dir: Path

    def grid(self, model: str) -> dict[str, list[Any]]:
        return self.models[model].get("grid") or {}

    def rolling(self) -> list[Split]:
        return [s for name, s in self.splits.items() if name.startswith("rolling_")]


def feature_set(spec: dict[str, Any] | None) -> FeatureSet:
    """A feature-set entry from an experiment config -> FeatureSet."""
    spec = spec or {}
    return select_features(
        drop_groups={Group(g) for g in spec.get("drop_groups", [])},
        drop_columns=set(spec.get("drop_columns", [])),
        include_duration=bool(spec.get("include_duration", False)),
    )


MODEL_LABELS = {"constant": "Constant yes rate", "logreg": "Logistic regression", "boosting": "Gradient boosting"}

RESULT_COLUMNS = [
    "experiment", "split", "features", "model", "params", "val_average_precision",
    "test_rows", "test_yes_rate", "metric", "value", "low", "high",
]


def evaluate_setting(
    ctx: Context,
    experiment: str,
    split: Split,
    features_label: str,
    features: FeatureSet,
    model_names: list[str],
    intervals: bool,
) -> pd.DataFrame:
    """Tune and test every model on one split and feature set. Long format: one row per metric."""
    data = prepare(ctx.df, split, features)
    frames = []
    for name in model_names:
        result = train.run(name, ctx.grid(name), data, ctx.seed)
        if intervals:
            metrics = evaluate(data.y_test, result.test_proba, n_boot=ctx.n_boot, seed=ctx.seed)
        else:
            point = score(data.y_test, result.test_proba)
            metrics = pd.DataFrame({"metric": list(point), "value": list(point.values()),
                                    "low": np.nan, "high": np.nan})
        frames.append(
            metrics.assign(
                experiment=experiment,
                split=split.name,
                features=features_label,
                model=name,
                params=json.dumps(result.tuned.params, sort_keys=True),
                val_average_precision=result.tuned.val_average_precision,
                test_rows=len(data.y_test),
                test_yes_rate=float(data.y_test.mean()),
            )
        )
    return pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
