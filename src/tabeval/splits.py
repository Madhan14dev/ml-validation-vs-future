"""Random, future and rolling splits. Each split holds row positions of a date-ordered frame.

Every split checks its own invariants when it is built, so an invalid split cannot exist:
no row in two parts, and for temporal splits, train < validation < test in date order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tabeval.config import SplitConfig
from tabeval.schema import PERIOD, ROW_ID, TARGET


@dataclass(frozen=True)
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    temporal: bool

    def __post_init__(self) -> None:
        parts = (self.train, self.val, self.test)
        if any(len(p) == 0 for p in parts):
            raise ValueError(f"{self.name}: every part must be non-empty")
        combined = np.concatenate(parts)
        if len(np.unique(combined)) != len(combined):
            raise ValueError(f"{self.name}: a row appears in more than one part")
        if self.temporal and not (self.train.max() < self.val.min() and self.val.max() < self.test.min()):
            raise ValueError(f"{self.name}: temporal split must train on earlier rows than it validates and tests on")


def part_sizes(n: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    """Validation and test sizes are rounded; training takes the remainder."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    n_val, n_test = round(fractions[1] * n), round(fractions[2] * n)
    return n - n_val - n_test, n_val, n_test


def random_split(y: np.ndarray, fractions: tuple[float, float, float], seed: int) -> Split:
    """Stratified random split: every part keeps the overall yes rate."""
    positions = np.arange(len(y))
    _, n_val, n_test = part_sizes(len(y), fractions)
    rest, test = train_test_split(positions, test_size=n_test, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=n_val, stratify=y[rest], random_state=seed)
    return Split("random", np.sort(train), np.sort(val), np.sort(test), temporal=False)


def future_split(n: int, fractions: tuple[float, float, float]) -> Split:
    """Consecutive blocks in date order: train on the oldest rows, test on the newest."""
    n_train, n_val, _ = part_sizes(n, fractions)
    positions = np.arange(n)
    return Split(
        "future",
        positions[:n_train],
        positions[n_train : n_train + n_val],
        positions[n_train + n_val :],
        temporal=True,
    )


def rolling_splits(n: int, n_blocks: int) -> list[Split]:
    """Expanding windows over equal date-ordered blocks.

    Window k trains on blocks 1..k, validates on block k+1 and tests on block k+2,
    which gives n_blocks - 2 windows.
    """
    if n_blocks < 3:
        raise ValueError("rolling splits need at least 3 blocks")
    blocks = np.array_split(np.arange(n), n_blocks)
    return [
        Split(f"rolling_{k}", np.concatenate(blocks[:k]), blocks[k], blocks[k + 1], temporal=True)
        for k in range(1, n_blocks - 1)
    ]


def make_splits(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> dict[str, Split]:
    """All split strategies for a frame in date order (as returned by data.load_dataset)."""
    if not np.array_equal(df[ROW_ID].to_numpy(), np.arange(len(df))):
        raise ValueError("frame must be in original file (date) order with a 0..n-1 row_id")
    y = df[TARGET].to_numpy()
    splits = [random_split(y, cfg.fractions, seed), future_split(len(df), cfg.fractions)]
    splits += rolling_splits(len(df), cfg.rolling_blocks)
    return {s.name: s for s in splits}


def summarise(df: pd.DataFrame, splits: dict[str, Split]) -> pd.DataFrame:
    """One row per split part: size, yes rate and the calendar period it covers."""
    rows = []
    for split in splits.values():
        for part in ("train", "val", "test"):
            sub = df.iloc[getattr(split, part)]
            rows.append(
                {
                    "split": split.name,
                    "part": part,
                    "rows": len(sub),
                    "yes_rate": round(sub[TARGET].mean(), 4),
                    "first_period": sub[PERIOD].min(),
                    "last_period": sub[PERIOD].max(),
                }
            )
    return pd.DataFrame(rows)
