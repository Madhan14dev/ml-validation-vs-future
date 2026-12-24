"""A small synthetic frame shaped like the UCI file, so the checks run without downloading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabeval.config import SplitConfig, load_base_config
from tabeval.data import clean
from tabeval.schema import RAW_COLUMNS

# Date-ordered months spanning three years, like the real file (May 2008 to Nov 2010).
MONTH_SEQUENCE = ["may", "jun", "jul", "nov", "dec", "mar", "apr", "may", "oct", "mar", "jun", "nov"]
ROWS_PER_MONTH = 50


def make_raw(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = np.repeat(MONTH_SEQUENCE, ROWS_PER_MONTH)
    n = len(months)
    raw = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "job": rng.choice(["admin.", "technician", "unknown"], n),
            "marital": rng.choice(["married", "single"], n),
            "education": rng.choice(["university.degree", "high.school", "unknown"], n),
            "default": rng.choice(["no", "unknown"], n),
            "housing": rng.choice(["yes", "no"], n),
            "loan": rng.choice(["yes", "no"], n),
            "contact": rng.choice(["cellular", "telephone"], n),
            "month": months,
            "day_of_week": rng.choice(["mon", "tue", "wed", "thu", "fri"], n),
            "duration": rng.integers(0, 2000, n),
            "campaign": rng.integers(1, 10, n),
            "pdays": np.where(rng.random(n) < 0.9, 999, rng.integers(0, 27, n)),
            "previous": rng.integers(0, 3, n),
            "poutcome": rng.choice(["nonexistent", "failure", "success"], n),
            "emp.var.rate": rng.normal(0, 1, n),
            "cons.price.idx": rng.normal(93, 0.5, n),
            "cons.conf.idx": rng.normal(-40, 4, n),
            "euribor3m": rng.normal(3, 1, n),
            "nr.employed": rng.normal(5100, 50, n),
            "y": rng.choice(["no", "yes"], n, p=[0.85, 0.15]),
        }
    )
    assert tuple(raw.columns) == RAW_COLUMNS
    return raw


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def df(raw: pd.DataFrame) -> pd.DataFrame:
    return clean(raw, first_year=2008)


@pytest.fixture(scope="session")
def split_cfg() -> SplitConfig:
    return SplitConfig(fractions=(0.6, 0.2, 0.2), rolling_blocks=8)


@pytest.fixture(scope="session")
def real_df() -> pd.DataFrame:
    """The real cleaned data; tests that use it are skipped when the file is absent."""
    cfg = load_base_config().data
    if not cfg.raw_path.exists():
        pytest.skip("real data not downloaded (run `python -m tabeval data`)")
    from tabeval.data import load_dataset

    return load_dataset(cfg)
