"""Download, verify and clean the UCI Bank Marketing data (bank-additional-full.csv)."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from tabeval.config import DataConfig
from tabeval.schema import FEATURES, PERIOD, RAW_COLUMNS, ROW_ID, TARGET, YEAR

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
MONTH_NUMBER = {m: i for i, m in enumerate(MONTHS, start=1)}
NEVER_CONTACTED_PDAYS = 999


class ChecksumError(RuntimeError):
    pass


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(cfg: DataConfig, force: bool = False) -> Path:
    """Fetch the UCI archive, extract the CSV and check its SHA-256. Returns the CSV path."""
    dest = cfg.raw_path
    if dest.exists() and not force:
        verify(dest, cfg.sha256)
        return dest

    with urllib.request.urlopen(cfg.url, timeout=60) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(cfg.inner_zip)))
    csv_bytes = inner.read(cfg.member)

    actual = sha256_of(csv_bytes)
    if actual != cfg.sha256:
        raise ChecksumError(f"{cfg.member}: expected SHA-256 {cfg.sha256}, got {actual}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(csv_bytes)
    return dest


def verify(path: Path, expected_sha256: str) -> None:
    actual = sha256_of(path.read_bytes())
    if actual != expected_sha256:
        raise ChecksumError(f"{path}: expected SHA-256 {expected_sha256}, got {actual}")


def read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    if tuple(df.columns) != RAW_COLUMNS:
        raise ValueError(f"Unexpected columns in {path}: {list(df.columns)}")
    return df


def infer_year(months: pd.Series, first_year: int) -> pd.Series:
    """Infer the calendar year from date-ordered month names.

    Rows are in date order and no calendar month is skipped for a whole year, so a new
    year starts wherever the month number drops (for example dec -> mar).
    """
    month_number = months.map(MONTH_NUMBER)
    if month_number.isna().any():
        raise ValueError(f"Unknown month values: {sorted(months[month_number.isna()].unique())}")
    new_year = month_number.diff().fillna(0) < 0
    return (first_year + new_year.cumsum()).astype(int)


def clean(raw: pd.DataFrame, first_year: int) -> pd.DataFrame:
    """Rename to snake_case, add row id, year, period and the never-contacted flag.

    Rows are kept in file (date) order and none are dropped. "unknown" stays a category.
    """
    rename = {c.raw_name: c.name for c in FEATURES if c.raw_name != c.name and c.name != "never_contacted"}
    df = raw.rename(columns=rename).reset_index(drop=True)

    df.insert(0, ROW_ID, np.arange(len(df)))
    df[YEAR] = infer_year(df["month"], first_year)
    df[PERIOD] = df[YEAR].astype(str) + "-" + df["month"].map(MONTH_NUMBER).map("{:02d}".format)

    never = df["pdays"] == NEVER_CONTACTED_PDAYS
    df["never_contacted"] = never.astype(int)
    df["pdays"] = df["pdays"].where(~never, 0)

    df[TARGET] = df[TARGET].map({"yes": 1, "no": 0}).astype(int)
    return df


def load_dataset(cfg: DataConfig) -> pd.DataFrame:
    """Verified raw file -> cleaned frame. Fails if the file is missing or altered."""
    if not cfg.raw_path.exists():
        raise FileNotFoundError(f"{cfg.raw_path} not found; run `python -m tabeval data` first")
    verify(cfg.raw_path, cfg.sha256)
    return clean(read_raw(cfg.raw_path), cfg.first_year)
