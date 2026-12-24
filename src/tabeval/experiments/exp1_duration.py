"""Experiment 1: train with and without call duration. Prediction: leakage inflates every model."""

from __future__ import annotations

import pandas as pd

from tabeval.config import load_yaml
from tabeval.experiments.common import Context, evaluate_setting, feature_set

NAME = "exp1_duration"


def run(ctx: Context) -> pd.DataFrame:
    cfg = load_yaml(NAME)
    split = ctx.splits[cfg["split"]]
    return pd.concat(
        [
            evaluate_setting(ctx, NAME, split, label, feature_set(spec), cfg["models"], intervals=True)
            for label, spec in cfg["feature_sets"].items()
        ],
        ignore_index=True,
    )
