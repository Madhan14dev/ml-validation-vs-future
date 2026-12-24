"""Run every experiment end to end on the synthetic sample, with small grids, into a temporary folder."""

import pandas as pd
import pytest

from tabeval.config import load_yaml
from tabeval.evaluate import METRICS
from tabeval.experiments import EXPERIMENTS, Context, run_experiments
from tabeval.splits import make_splits

SMALL_MODELS = {
    "constant": {"grid": {}},
    "logreg": {"grid": {"C": [0.1, 1.0]}},
    "boosting": {"grid": {"max_iter": [10], "max_leaf_nodes": [7]}},
}


@pytest.fixture(scope="module")
def run(df, split_cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("reports")
    ctx = Context(
        df=df,
        splits=make_splits(df, split_cfg, seed=0),
        models=SMALL_MODELS,
        seed=0,
        n_boot=20,
        tables_dir=out / "tables",
        figures_dir=out / "figures",
    )
    return ctx, run_experiments(ctx, list(EXPERIMENTS))


def test_results_table_covers_every_setting(run):
    _, results = run
    n_metrics, n_models = len(METRICS), 3
    exp3 = load_yaml("exp3_features")
    expected = {
        "exp1_duration": 2 * n_models * n_metrics,
        "exp2_splits": 2 * n_models * n_metrics,
        "exp3_features": (1 + 6) * len(exp3["feature_sets"]) * n_models * n_metrics,
    }
    assert results.groupby("experiment").size().to_dict() == expected


def test_headline_rows_have_intervals_and_rolling_rows_do_not(run):
    _, results = run
    rolling = results["split"].str.startswith("rolling_")
    assert results.loc[~rolling, ["low", "high"]].notna().all().all()
    assert results.loc[rolling, ["low", "high"]].isna().all().all()
    headline = results[~rolling]
    assert (headline["low"] <= headline["high"]).all()


def test_only_experiment_1_uses_duration(run):
    _, results = run
    assert set(results.loc[results["features"] == "with_duration", "experiment"]) == {"exp1_duration"}


def test_every_output_file_is_written(run):
    ctx, _ = run
    tables = {p.name for p in ctx.tables_dir.iterdir()}
    figures = {p.name for p in ctx.figures_dir.iterdir()}
    assert {"results.csv", "exp1_duration.csv", "exp2_splits.csv", "exp3_features.csv",
            "exp3_features_rolling_summary.csv", "exp4_learning_rate.csv",
            "exp4_learning_rate_numpy_parity.csv", "learning_curves.csv"} <= tables
    assert {"exp2_random_vs_future.png", "exp3_features_rolling.png", "exp4_learning_rate.png",
            "learning_curves.png"} <= figures


def test_learning_rate_sweep_has_one_row_per_multiplier(run):
    ctx, _ = run
    sweep = pd.read_csv(ctx.tables_dir / "exp4_learning_rate.csv")
    assert sweep["multiplier"].tolist() == load_yaml("exp4_learning_rate")["multipliers"]


def test_numpy_parity_holds_on_sample(run):
    ctx, _ = run
    parity = pd.read_csv(ctx.tables_dir / "exp4_learning_rate_numpy_parity.csv").iloc[0]
    assert parity["numpy_converged"]
    assert parity["max_abs_probability_difference"] < 1e-4


def test_unknown_experiment_is_rejected(run):
    ctx, _ = run
    with pytest.raises(KeyError, match="unknown experiments"):
        run_experiments(ctx, ["exp9"])
