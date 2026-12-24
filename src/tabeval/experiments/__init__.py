"""Experiments 1-4 and the learning curves. Each writes its own tables and figures.

Experiments 1-3 also return their results in one long format, which makes up results.csv.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from tabeval import reporting
from tabeval.experiments import exp1_duration, exp2_splits, exp3_features, exp4_learning_rate, learning_curves
from tabeval.experiments.common import Context

EXPERIMENTS: dict[str, Callable[[Context], pd.DataFrame | None]] = {
    exp1_duration.NAME: exp1_duration.run,
    exp2_splits.NAME: exp2_splits.run,
    exp3_features.NAME: exp3_features.run,
    exp4_learning_rate.NAME: exp4_learning_rate.run,
    learning_curves.NAME: learning_curves.run,
}

RESULT_EXPERIMENTS = (exp1_duration.NAME, exp2_splits.NAME, exp3_features.NAME)


def run_experiments(
    ctx: Context, names: list[str], progress: Callable[[str], None] | None = None
) -> pd.DataFrame | None:
    """Run the named experiments in order. Returns results.csv content when experiments 1-3 all ran."""
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        raise KeyError(f"unknown experiments {sorted(unknown)}; choose from {list(EXPERIMENTS)}")
    results = {}
    for name in names:
        if progress:
            progress(f"... {name}")
        table = EXPERIMENTS[name](ctx)
        if table is not None:
            reporting.write_table(table, ctx.tables_dir / f"{name}.csv")
            results[name] = table
    if not set(RESULT_EXPERIMENTS) <= set(results):
        return None
    combined = pd.concat([results[n] for n in RESULT_EXPERIMENTS], ignore_index=True)
    reporting.write_table(combined, ctx.tables_dir / "results.csv")
    return combined


__all__ = ["EXPERIMENTS", "Context", "run_experiments"]
