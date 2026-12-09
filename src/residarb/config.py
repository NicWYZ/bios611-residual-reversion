"""The project's parameters, read from configs/course.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DataConfig:
    start: date
    end: date
    cache_dir: str


@dataclass(frozen=True)
class UniverseConfig:
    min_history_days: int
    liquidity_window: int
    min_median_dollar_volume: float


@dataclass(frozen=True)
class FactorConfig:
    K: int
    corr_window: int
    loading_window: int
    winsor_mad: float


@dataclass(frozen=True)
class SignalConfig:
    L: int


@dataclass(frozen=True)
class OUConfig:
    max_reversion_time_frac: float
    gpz_threshold: float
    gpz_min_r2: float
    null_sim_paths: int


@dataclass(frozen=True)
class WalkForwardConfig:
    first_test_date: date


@dataclass(frozen=True)
class CostConfig:
    borrow_annual: float
    sensitivity_bps: tuple[float, ...]


@dataclass(frozen=True)
class StudyConfig:
    data: DataConfig
    universe: UniverseConfig
    factors: FactorConfig
    signal: SignalConfig
    ou: OUConfig
    walkforward: WalkForwardConfig
    costs: CostConfig


SECTIONS = {
    "data": DataConfig,
    "universe": UniverseConfig,
    "factors": FactorConfig,
    "signal": SignalConfig,
    "ou": OUConfig,
    "walkforward": WalkForwardConfig,
    "costs": CostConfig,
}


def load_config(path: str | Path) -> StudyConfig:
    raw = yaml.safe_load(Path(path).read_text())
    raw["costs"]["sensitivity_bps"] = tuple(raw["costs"]["sensitivity_bps"])
    return StudyConfig(**{name: cls(**raw[name]) for name, cls in SECTIONS.items()})
