"""Typed config loading. A typo in a YAML key fails loudly here instead of silently later."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from outage.paths import CONFIG_DIR


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------- base.yaml ----------------
class PathsCfg(_Strict):
    data_dir: str
    results_dir: str


class StudyCfg(_Strict):
    years: list[int]
    states: dict[str, str]  # postal code -> 2-digit state FIPS
    timezone_of_record: str = "UTC"

    @field_validator("states")
    @classmethod
    def _fips_two_digits(cls, v: dict[str, str]) -> dict[str, str]:
        for k, f in v.items():
            if not (isinstance(f, str) and len(f) == 2 and f.isdigit()):
                raise ValueError(f"state FIPS for {k} must be a 2-digit string, got {f!r}")
        return v

    @property
    def state_fips(self) -> list[str]:
        return sorted(self.states.values())


class DownloadsCfg(_Strict):
    noaa_base_url: str
    tiger_county_url: str


class BaseCfg(_Strict):
    paths: PathsCfg
    study: StudyCfg
    downloads: DownloadsCfg
    seed: int


# ---------------- targets.yaml ----------------
class StormWindowCfg(_Strict):
    source: str
    pad_before_hours: int = Field(ge=0)
    pad_after_hours: int = Field(ge=0)
    label_start_offset_hours: int = Field(le=0)
    peak_search_after_hours: int = Field(ge=0)
    event_types: list[str]
    cluster_max_gap_hours: float = Field(gt=0)
    cluster_max_span_hours: float = Field(gt=0)
    footprint_buffer_rings: int = Field(ge=0)


class OutageTargetCfg(_Strict):
    primary: str
    secondary: str
    normalization: str
    denominator: str


class RestorationCfg(_Strict):
    start: str
    end_threshold_frac_of_peak: float = Field(gt=0, lt=1)
    censor_at_hours: int = Field(gt=0)
    min_peak_frac: float = Field(ge=0, lt=1)
    min_peak_customers: int = Field(ge=0)
    stale_feed_hours: float = Field(gt=0)


class CoverageCfg(_Strict):
    min_pct_covered: float = Field(ge=0, le=1)
    flatline_neighbor_frac: float = Field(ge=0, le=1)
    partial_feed_frac: float = Field(ge=0, le=1)
    max_frac_missing: float = Field(ge=0, le=1)
    residual_frac_of_peak: float = Field(ge=0, le=1)
    residual_min_peak_frac: float = Field(ge=0, le=1)


class WeatherCfg(_Strict):
    mode: str
    ablation: str
    post_event_hours: int = Field(ge=0)


class TargetsCfg(_Strict):
    storm_window: StormWindowCfg
    outage_target: OutageTargetCfg
    restoration_target: RestorationCfg
    coverage: CoverageCfg
    weather: WeatherCfg
    forecast_lead_time_hours: int = Field(ge=0)


def _read(name: str) -> dict:
    with open(CONFIG_DIR / name) as f:
        return yaml.safe_load(f)


@lru_cache
def load_base() -> BaseCfg:
    return BaseCfg(**_read("base.yaml"))


@lru_cache
def load_targets() -> TargetsCfg:
    return TargetsCfg(**_read("targets.yaml"))


def config_hash(*cfgs: BaseModel) -> str:
    """Short stable hash of configs -- stamp it on every results file."""
    payload = json.dumps([c.model_dump() for c in cfgs], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:10]
