import numpy as np
import pytest

from tabeval.schema import TARGET
from tabeval.splits import Split, future_split, make_splits, part_sizes, random_split, rolling_splits


def parts(split):
    return split.train, split.val, split.test


@pytest.fixture
def splits(df, split_cfg):
    return make_splits(df, split_cfg, seed=0)


def test_no_row_is_in_two_parts(splits):
    for split in splits.values():
        combined = np.concatenate(parts(split))
        assert len(np.unique(combined)) == len(combined), split.name


def test_random_and_future_use_every_row_once(df, splits):
    for name in ("random", "future"):
        assert sorted(np.concatenate(parts(splits[name])).tolist()) == list(range(len(df)))


def test_temporal_splits_never_train_on_later_rows(splits):
    temporal = [s for s in splits.values() if s.name != "random"]
    assert len(temporal) == 1 + 6
    for split in temporal:
        assert split.train.max() < split.val.min(), split.name
        assert split.val.max() < split.test.min(), split.name


def test_part_sizes_match_plan_for_real_row_count():
    assert part_sizes(41188, (0.6, 0.2, 0.2)) == (24712, 8238, 8238)


def test_random_split_is_stratified(df, split_cfg):
    y = df[TARGET].to_numpy()
    split = random_split(y, split_cfg.fractions, seed=0)
    for idx in parts(split):
        assert y[idx].mean() == pytest.approx(y.mean(), abs=0.02)


def test_rolling_windows_expand_and_cover_the_past():
    windows = rolling_splits(80, n_blocks=8)
    assert [len(w.train) for w in windows] == [10, 20, 30, 40, 50, 60]
    for w in windows:
        assert w.train.min() == 0
        assert w.train.max() + 1 == w.val.min()


def test_split_rejects_overlap():
    with pytest.raises(ValueError, match="more than one part"):
        Split("bad", np.array([0, 1]), np.array([1]), np.array([2]), temporal=False)


def test_split_rejects_training_on_the_future():
    with pytest.raises(ValueError, match="temporal"):
        Split("bad", np.array([5, 6]), np.array([0]), np.array([9]), temporal=True)


def test_make_splits_rejects_frame_out_of_date_order(df, split_cfg):
    with pytest.raises(ValueError, match="date"):
        make_splits(df.sample(frac=1, random_state=0), split_cfg, seed=0)


def test_future_split_sizes(df, split_cfg):
    split = future_split(len(df), split_cfg.fractions)
    assert (len(split.train), len(split.val), len(split.test)) == part_sizes(len(df), split_cfg.fractions)


def test_real_future_split_periods_match_plan(real_df):
    split = future_split(len(real_df), (0.6, 0.2, 0.2))
    train, test = real_df.iloc[split.train], real_df.iloc[split.test]
    assert (train["period"].min(), train["period"].max()) == ("2008-05", "2008-11")
    assert (test["period"].min(), test["period"].max()) == ("2009-05", "2010-11")
