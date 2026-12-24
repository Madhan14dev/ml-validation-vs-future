"""Typed access to the YAML files in configs/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"


@dataclass(frozen=True)
class DataConfig:
    url: str
    inner_zip: str
    member: str
    sha256: str
    raw_path: Path
    first_year: int


@dataclass(frozen=True)
class SplitConfig:
    fractions: tuple[float, float, float]
    rolling_blocks: int


@dataclass(frozen=True)
class BaseConfig:
    seed: int
    data: DataConfig
    splits: SplitConfig
    n_boot: int


def load_yaml(name: str) -> dict[str, Any]:
    """Read configs/<name>.yaml."""
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_base_config() -> BaseConfig:
    raw = load_yaml("base")
    data = raw["data"]
    splits = raw["splits"]
    return BaseConfig(
        seed=int(raw["seed"]),
        data=DataConfig(
            url=data["url"],
            inner_zip=data["inner_zip"],
            member=data["member"],
            sha256=data["sha256"],
            raw_path=PROJECT_ROOT / data["raw_path"],
            first_year=int(data["first_year"]),
        ),
        splits=SplitConfig(
            fractions=tuple(float(f) for f in splits["fractions"]),
            rolling_blocks=int(splits["rolling_blocks"]),
        ),
        n_boot=int(raw["evaluation"]["n_boot"]),
    )
