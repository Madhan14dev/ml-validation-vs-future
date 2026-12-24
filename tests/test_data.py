import pandas as pd
import pytest

from tabeval.data import NEVER_CONTACTED_PDAYS, infer_year
from tabeval.schema import ROW_ID, TARGET, YEAR


def test_infer_year_starts_new_year_where_month_drops():
    months = pd.Series(["may", "may", "dec", "mar", "nov", "mar"])
    assert infer_year(months, 2008).tolist() == [2008, 2008, 2008, 2009, 2009, 2010]


def test_infer_year_rejects_unknown_month():
    with pytest.raises(ValueError, match="Unknown month"):
        infer_year(pd.Series(["may", "maj"]), 2008)


def test_clean_keeps_every_row_in_file_order(raw, df):
    assert len(df) == len(raw)
    assert df[ROW_ID].tolist() == list(range(len(raw)))
    assert df[YEAR].iloc[0] == 2008
    first_march = df.index[df["month"] == "mar"][0]
    assert df[YEAR].iloc[first_march - 1] == 2008 and df[YEAR].iloc[first_march] == 2009
    assert df[YEAR].iloc[-1] == 2010


def test_clean_turns_pdays_999_into_flag(raw, df):
    never = raw["pdays"] == NEVER_CONTACTED_PDAYS
    assert (df["never_contacted"] == never.astype(int)).all()
    assert (df.loc[never, "pdays"] == 0).all()
    assert (df["pdays"] != NEVER_CONTACTED_PDAYS).all()


def test_clean_encodes_target_as_0_1(raw, df):
    assert set(df[TARGET].unique()) <= {0, 1}
    assert df[TARGET].sum() == (raw["y"] == "yes").sum()


def test_real_data_matches_plan(real_df):
    assert len(real_df) == 41188
    assert real_df[TARGET].mean() == pytest.approx(0.1127, abs=1e-4)
    year_starts = real_df.index[real_df[YEAR].diff() == 1].tolist()
    assert year_starts == [27690, 39130]
