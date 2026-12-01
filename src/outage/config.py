"""Typed config loading. A typo in a YAML key fails loudly here instead of silently later."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


# ---------------- splits.yaml ----------------
class TimeSplitCfg(_Strict):
    train_years: list[int] = Field(min_length=1)
    val_years: list[int] = Field(min_length=1)
    test_years: list[int] = Field(min_length=1)
    purge_across_boundary: bool = True

    @model_validator(mode="after")
    def _ordered_and_disjoint(self) -> TimeSplitCfg:
        blocks = [self.train_years, self.val_years, self.test_years]
        flat = [y for b in blocks for y in b]
        if len(flat) != len(set(flat)):
            raise ValueError(f"split years overlap: {blocks}")
        for earlier, later in zip(blocks, blocks[1:], strict=False):
            if max(earlier) >= min(later):
                raise ValueError(f"split blocks must be in time order, got {blocks}")
        return self

    @property
    def model_years(self) -> list[int]:
        """Years used to fit the final model (train + val)."""
        return sorted(self.train_years + self.val_years)


class GroupedCvCfg(_Strict):
    n_splits: int = Field(ge=2)
    exclude_test_years: bool = True


class SplitsCfg(_Strict):
    time_split: TimeSplitCfg
    grouped_cv: GroupedCvCfg


# ---------------- features.yaml ----------------
class FeatureSetCfg(_Strict):
    exclude_prefixes: list[str] = Field(default_factory=list)
    exclude_columns: list[str] = Field(default_factory=list)


class FeaturesCfg(_Strict):
    prefixes: list[str] = Field(min_length=1)
    drop: dict[str, str]  # column -> reason it is not a model input
    categorical: list[str]
    sets: dict[str, FeatureSetCfg] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> FeaturesCfg:
        pref = tuple(self.prefixes)
        for name, s in self.sets.items():
            unknown = set(s.exclude_prefixes) - set(self.prefixes)
            if unknown:
                raise ValueError(f"feature set {name!r} excludes unknown prefixes {unknown}")
        set_cols = [c for s in self.sets.values() for c in s.exclude_columns]
        stray = [c for c in [*self.drop, *self.categorical, *set_cols] if not c.startswith(pref)]
        if stray:
            raise ValueError(
                f"columns without a feature prefix can't be dropped/categorical: {stray}"
            )
        both = set(self.drop) & set(self.categorical)
        if both:
            raise ValueError(f"columns both dropped and categorical: {both}")
        return self


# ---------------- models/baselines.yaml ----------------
Stat = Literal["mean", "median"]


class ClimatologyCfg(_Strict):
    stats: list[Stat] = Field(min_length=1)
    min_storms: int = Field(ge=1)


class PersistenceCfg(_Strict):
    fallback_stat: Stat


class BaselinesCfg(_Strict):
    target: str
    climatology: ClimatologyCfg
    persistence: PersistenceCfg


# ---------------- evaluation.yaml ----------------
class BootstrapCfg(_Strict):
    n_resamples: int = Field(ge=100)
    seed: int
    level: float = Field(gt=0, lt=1)


class RobustnessVariantCfg(_Strict):
    name: str
    target: str | None = None  # None = keep the main target
    drop_rows_where: str | None = None  # a boolean panel column; True rows are removed

    @model_validator(mode="after")
    def _changes_something(self) -> RobustnessVariantCfg:
        if self.target is None and self.drop_rows_where is None:
            raise ValueError(f"robustness variant {self.name!r} changes nothing")
        return self


class EvaluationCfg(_Strict):
    bootstrap: BootstrapCfg
    comparisons: list[tuple[str, str]]
    robustness: list[RobustnessVariantCfg] = Field(default_factory=list)
    crps_comparisons: list[tuple[str, str]] = Field(default_factory=list)
    cnn_comparisons: list[tuple[str, str]] = Field(default_factory=list)
    final_dist_comparisons: list[tuple[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_variants(self) -> EvaluationCfg:
        names = [v.name for v in self.robustness]
        if len(names) != len(set(names)) or "main" in names:
            raise ValueError(f"robustness variant names must be unique and not 'main': {names}")
        return self


# ---------------- models/lgbm_point.yaml ----------------
class LgbmPointCfg(_Strict):
    target: str
    feature_sets: list[str] = Field(min_length=1)
    transforms: list[Literal["raw", "log"]] = Field(min_length=1)
    log_eps: float = Field(gt=0)
    seed: int
    max_rounds: int = Field(gt=0)
    early_stopping_rounds: int = Field(gt=0)
    fixed: dict[str, int | float]
    grid: dict[str, list[int | float]] = Field(min_length=1)

    @model_validator(mode="after")
    def _grid_ok(self) -> LgbmPointCfg:
        both = set(self.fixed) & set(self.grid)
        if both:
            raise ValueError(f"parameters both fixed and in the grid: {both}")
        empty = [k for k, v in self.grid.items() if not v]
        if empty:
            raise ValueError(f"empty grid values for: {empty}")
        return self


def _read(name: str) -> dict:
    with open(CONFIG_DIR / name) as f:
        return yaml.safe_load(f)


@lru_cache
def load_base() -> BaseCfg:
    return BaseCfg(**_read("base.yaml"))


@lru_cache
def load_targets() -> TargetsCfg:
    return TargetsCfg(**_read("targets.yaml"))


@lru_cache
def load_splits() -> SplitsCfg:
    return SplitsCfg(**_read("splits.yaml"))


@lru_cache
def load_features() -> FeaturesCfg:
    return FeaturesCfg(**_read("features.yaml"))


@lru_cache
def load_baselines() -> BaselinesCfg:
    return BaselinesCfg(**_read("models/baselines.yaml"))


# ---------------- models/lgbm_quantile.yaml ----------------
class ConformalCfg(_Strict):
    scales: list[Literal["raw", "log"]] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> ConformalCfg:
        if len(set(self.scales)) != len(self.scales):
            raise ValueError(f"duplicate conformal scales: {self.scales}")
        return self


class EnsembleCfg(_Strict):
    # qavg: average the seeds' quantiles level by level (one smoothed distribution);
    # mixture: pool the seeds' distributions (wider where the seeds disagree)
    combine: list[Literal["qavg", "mixture"]] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> EnsembleCfg:
        if len(set(self.combine)) != len(self.combine):
            raise ValueError(f"duplicate ensemble rules: {self.combine}")
        return self


class LgbmQuantileCfg(_Strict):
    target: str
    quantiles: list[float] = Field(min_length=2)
    feature_sets: list[str] = Field(min_length=1)
    transforms: list[Literal["raw", "log"]] = Field(min_length=1)
    log_eps: float = Field(gt=0)
    seeds: list[int] = Field(min_length=1)
    max_rounds: int = Field(gt=0)
    early_stopping_rounds: int = Field(gt=0)
    fixed: dict[str, int | float]
    conformal: ConformalCfg | None = None  # None: no recalibration step
    ensemble: EnsembleCfg | None = None  # None: only the first seed's model

    @model_validator(mode="after")
    def _levels_ok(self) -> LgbmQuantileCfg:
        q = self.quantiles
        if any(b <= a for a, b in zip(q, q[1:], strict=False)) or q[0] <= 0 or q[-1] >= 1:
            raise ValueError(f"quantiles must be strictly increasing inside (0, 1): {q}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"duplicate seeds: {self.seeds}")
        if self.ensemble is not None and len(self.seeds) < 2:
            raise ValueError("an ensemble needs at least two seeds")
        return self


@lru_cache
def load_lgbm_quantile() -> LgbmQuantileCfg:
    return LgbmQuantileCfg(**_read("models/lgbm_quantile.yaml"))


# ---------------- grids.yaml (Phase 3 CNN) ----------------
class Era5Cfg(_Strict):
    dataset: str
    variables: dict[str, str] = Field(min_length=1)  # CDS request name -> netCDF short name
    area: tuple[float, float, float, float]  # north, west, south, east
    resolution: float = Field(gt=0)
    pre_hours: int = Field(ge=0)

    @model_validator(mode="after")
    def _area_ok(self) -> Era5Cfg:
        n, w, s, e = self.area
        if not (n > s and e > w):
            raise ValueError(f"area must be [north, west, south, east], got {self.area}")
        for v in self.area:
            if abs(v / self.resolution - round(v / self.resolution)) > 1e-9:
                raise ValueError(f"area edge {v} is not on the {self.resolution} deg grid")
        if len(set(self.variables.values())) != len(self.variables):
            raise ValueError("two ERA5 variables share a short name")
        return self


class PatchCfg(_Strict):
    size: int = Field(ge=1)

    @field_validator("size")
    @classmethod
    def _odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("patch size must be odd, so the county sits in the centre cell")
        return v


class GridsCfg(_Strict):
    era5: Era5Cfg
    patch: PatchCfg


@lru_cache
def load_grids() -> GridsCfg:
    return GridsCfg(**_read("grids.yaml"))


# ---------------- models/cnn.yaml ----------------
class CnnNetworkCfg(_Strict):
    conv_channels: list[int] = Field(min_length=1)
    hidden: list[int] = Field(min_length=1)
    dropout: float = Field(ge=0, lt=1)


class CnnTrainCfg(_Strict):
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    max_epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    device: Literal["cpu", "mps", "cuda", "auto"] = "cpu"


class CnnCfg(_Strict):
    target: str
    feature_set: str
    log_eps: float = Field(gt=0)
    variants: list[Literal["cnn", "mlp"]] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    network: CnnNetworkCfg
    train: CnnTrainCfg
    log1p_channels: list[str] = Field(default_factory=list)
    log1p_min_skew: float = 2.0
    conformal: ConformalCfg | None = None

    @model_validator(mode="after")
    def _unique(self) -> CnnCfg:
        for name, xs in (("variants", self.variants), ("seeds", self.seeds)):
            if len(set(xs)) != len(xs):
                raise ValueError(f"duplicate {name}: {xs}")
        return self


@lru_cache
def load_cnn() -> CnnCfg:
    return CnnCfg(**_read("models/cnn.yaml"))


# ---------------- models/copula.yaml (Phase 4) ----------------
COPULA_STRUCTURES = (
    "independent",
    "exchangeable",
    "exp_decay",
    "exp_decay_floor",
    "exp_decay_size_floor",
    "blend",
)


class CopulaPitCfg(_Strict):
    tails: Literal["random", "mid"]
    draws: int = Field(ge=1)
    clip: float = Field(gt=0, lt=0.01)
    seed: int


class CopulaScenarioCfg(_Strict):
    n: int = Field(ge=100)
    seed: int


class CopulaSelectionCfg(_Strict):
    primary: Literal["variogram", "total_crps", "energy"]
    variogram_p: float = Field(gt=0, le=2)
    tail_level: float = Field(gt=0.5, lt=1)


class CopulaFitCfg(_Strict):
    blend_base: Literal["exchangeable", "exp_decay", "exp_decay_floor"]
    kappa_grid: list[float] = Field(min_length=1)
    min_eig: float = Field(gt=0, lt=0.1)
    distance_bins_km: list[float] = Field(min_length=2)

    @model_validator(mode="after")
    def _check(self) -> CopulaFitCfg:
        if any(k <= 0 for k in self.kappa_grid):
            raise ValueError(f"kappa values must be positive: {self.kappa_grid}")
        b = self.distance_bins_km
        if any(y <= x for x, y in zip(b, b[1:], strict=False)) or b[0] < 0:
            raise ValueError(f"distance bins must be increasing from >= 0: {b}")
        return self


class CopulaCfg(_Strict):
    marginal: str
    pit: CopulaPitCfg
    fit: CopulaFitCfg
    scenarios: CopulaScenarioCfg
    structures: list[Literal[COPULA_STRUCTURES]] = Field(min_length=2)
    selection: CopulaSelectionCfg

    @model_validator(mode="after")
    def _check(self) -> CopulaCfg:
        if not self.marginal.endswith("_cp"):
            raise ValueError(
                f"copula marginal must be a conformal-corrected model: {self.marginal}"
            )
        if "independent" not in self.structures:
            raise ValueError("the independence ablation (Sigma = I) must stay in `structures`")
        if len(set(self.structures)) != len(self.structures):
            raise ValueError(f"duplicate copula structures: {self.structures}")
        order = [COPULA_STRUCTURES.index(s) for s in self.structures]
        if order != sorted(order):
            raise ValueError(f"structures must be in order of simplicity: {COPULA_STRUCTURES}")
        return self

    @property
    def base_model(self) -> str:
        """The uncorrected model whose out-of-fold quantiles are stored (name without _cp)."""
        return self.marginal[: -len("_cp")]


@lru_cache
def load_copula() -> CopulaCfg:
    return CopulaCfg(**_read("models/copula.yaml"))


# ---------------- models/restoration.yaml ----------------
RESTORATION_MODELS = (
    "median_all",
    "median_by_size",
    "weibull_aft",
    "cox_ph",
    "lgbm_log",
    "lgbm_hazard",
)


class RestorationLabelCfg(_Strict):
    censor_at_next_storm: bool
    censor_at_block_boundary: bool
    min_followup_hours: float = Field(ge=0)


class RestorationFeaturesCfg(_Strict):
    base_set: str
    post_start_h: float = Field(ge=0)
    post_end_h: float = Field(gt=0)
    history_years: int = Field(ge=1)
    ablation: Literal["no_post"]

    @model_validator(mode="after")
    def _window(self) -> RestorationFeaturesCfg:
        if self.post_end_h <= self.post_start_h:
            raise ValueError("post_end_h must be after post_start_h")
        return self


class RestorationLinearCfg(_Strict):
    penalizer_grid: list[float] = Field(min_length=1)


class RestorationHazardCfg(_Strict):
    bin_edges_h: list[float] = Field(min_length=3)

    @model_validator(mode="after")
    def _edges(self) -> RestorationHazardCfg:
        e = self.bin_edges_h
        if e[0] != 0 or any(y <= x for x, y in zip(e, e[1:], strict=False)):
            raise ValueError(f"hazard bin edges must start at 0 and increase: {e}")
        return self


class RestorationSelectionCfg(_Strict):
    primary: Literal["mae_hours"]


class RestorationModelCfg(_Strict):
    label: RestorationLabelCfg
    features: RestorationFeaturesCfg
    size_bins: list[float] = Field(min_length=2)
    models: list[Literal[RESTORATION_MODELS]] = Field(min_length=2)
    linear: RestorationLinearCfg
    hazard: RestorationHazardCfg
    selection: RestorationSelectionCfg

    @model_validator(mode="after")
    def _check(self) -> RestorationModelCfg:
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"duplicate restoration models: {self.models}")
        order = [RESTORATION_MODELS.index(m) for m in self.models]
        if order != sorted(order):
            raise ValueError(f"models must be in order of simplicity: {RESTORATION_MODELS}")
        b = self.size_bins
        if any(y <= x for x, y in zip(b, b[1:], strict=False)):
            raise ValueError(f"size bins must increase: {b}")
        if self.hazard.bin_edges_h[-1] < 168:
            raise ValueError("the last hazard bin edge must reach the 168h censoring horizon")
        return self


@lru_cache
def load_restoration() -> RestorationModelCfg:
    return RestorationModelCfg(**_read("models/restoration.yaml"))


# ---------------- decision.yaml (Phase 6) ----------------
DECISION_POLICIES = (
    "population",
    "point_lgbm",
    "point_median",
    "dist_independent",
    "dist_copula",
    "dist_exact",
    "wait_and_see",
)
# added after the first 2023 look (docs/decisions.md 2026-11-29, deviation): a diagnostic and a
# reference rule. dist_exact runs in pre-positioned mode only, wait_and_see in recourse mode only.
PREPOSITIONED_ONLY = ("dist_exact",)
RECOURSE_ONLY = ("wait_and_see",)


class DecisionCfg(_Strict):
    local_capacity: Literal["train_median_label"] | float
    local_capacity_sensitivity: list[float] = Field(min_length=1)
    customers_per_crew: Literal["train_median_storm_20"] | float
    elasticity_sweep: list[float] = Field(min_length=1)
    elasticity_main: float
    budget_shares: list[float] = Field(min_length=1)
    fixed_budgets: list[float] = Field(min_length=1)
    recourse_value: float = Field(gt=0, lt=1)
    recourse_value_sensitivity: list[float] = Field(min_length=1)
    policies: list[Literal[DECISION_POLICIES]] = Field(min_length=2)
    point_model: str
    marginal: str
    copula_structure: str
    restoration_model: Literal[RESTORATION_MODELS]
    restoration_summary: Literal["mean"]
    restoration_sensitivity: Literal[RESTORATION_MODELS]
    restoration_peak_grid: int = Field(ge=5)
    truth_hours_sensitivity: Literal["observed"]
    min_counties: int = Field(ge=2)
    comparisons: list[tuple[str, str]] = Field(min_length=1)
    exact_quadrature_points: int = Field(ge=100)
    size_groups: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> DecisionCfg:
        if any(not 0 < e <= 1 for e in [*self.elasticity_sweep, self.elasticity_main]):
            raise ValueError("elasticities must lie in (0, 1]")
        if self.elasticity_main not in self.elasticity_sweep:
            raise ValueError("elasticity_main must be one of elasticity_sweep")
        if any(v <= 0 for v in [*self.budget_shares, *self.fixed_budgets]):
            raise ValueError("budgets must be positive")
        if any(not 0 < v < 1 for v in self.recourse_value_sensitivity):
            raise ValueError("recourse values must lie in (0, 1)")
        if len(set(self.policies)) != len(self.policies):
            raise ValueError(f"duplicate policies: {self.policies}")
        for a, b in self.comparisons:
            if a not in self.policies or b not in self.policies or a == b:
                raise ValueError(f"bad comparison {a} vs {b}")
        if not self.marginal.endswith("_cp"):
            raise ValueError("the decision layer uses the conformal-corrected marginal")
        return self


@lru_cache
def load_decision() -> DecisionCfg:
    return DecisionCfg(**_read("decision.yaml"))


@lru_cache
def load_evaluation() -> EvaluationCfg:
    return EvaluationCfg(**_read("evaluation.yaml"))


@lru_cache
def load_lgbm_point() -> LgbmPointCfg:
    return LgbmPointCfg(**_read("models/lgbm_point.yaml"))


def config_hash(*cfgs: BaseModel) -> str:
    """Short stable hash of configs -- stamp it on every results file."""
    payload = json.dumps([c.model_dump() for c in cfgs], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:10]


# ---------------- report.yaml (Phase 7) ----------------
FAILURE_FEATURES = (
    "log_counties",
    "log_customers_out",
    "rank_skill_median",
    "rank_skill_point",
    "rank_skill_gap",
    "county_spread",
    "surprise",
    "concentration",
    "forecast_concentration",
)


class HeadlineCfg(_Strict):
    elasticity: float
    budget: float
    restoration: Literal[RESTORATION_MODELS]


class HypothesisCfg(_Strict):
    id: str
    model: str
    reference: str
    feature: Literal[FAILURE_FEATURES]
    direction: Literal["positive", "negative"]


class FailureCfg(_Strict):
    tie_tol: float = Field(ge=0)
    alpha: float = Field(gt=0, lt=1)
    comparisons: list[tuple[str, str]] = Field(min_length=1)
    hypotheses: list[HypothesisCfg] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> FailureCfg:
        ids = [h.id for h in self.hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate hypothesis ids: {ids}")
        for name in [x for h in self.hypotheses for x in (h.model, h.reference)] + [
            x for pair in self.comparisons for x in pair
        ]:
            pol, _, mode = name.partition("|")
            if pol not in DECISION_POLICIES or mode not in ("prepositioned", "recourse"):
                raise ValueError(f"bad policy|mode {name!r}")
        return self


class CrewMapsCfg(_Strict):
    model: Literal[DECISION_POLICIES]
    reference: Literal[DECISION_POLICIES]


class ReportCfg(_Strict):
    headline: HeadlineCfg
    storm_families: dict[str, list[str]] = Field(min_length=1)
    family_min_storms: int = Field(ge=1)
    wilcoxon_tie_tol: float = Field(ge=0)
    failure: FailureCfg
    crew_maps: CrewMapsCfg

    @model_validator(mode="after")
    def _check(self) -> ReportCfg:
        types = [t for v in self.storm_families.values() for t in v]
        if len(set(types)) != len(types):
            raise ValueError("a storm type is in two families")
        return self


@lru_cache
def load_report() -> ReportCfg:
    return ReportCfg(**_read("report.yaml"))


# ---------------------------------------------------------------------------------- demo (Phase 9)


class DemoPlanCfg(_Strict):
    key: str  # policy|mode
    label: str
    note: str

    @field_validator("key")
    @classmethod
    def _key(cls, v: str) -> str:
        pol, _, mode = v.partition("|")
        if pol not in DECISION_POLICIES or mode not in ("prepositioned", "recourse"):
            raise ValueError(f"bad policy|mode {v!r}")
        if pol in (RECOURSE_ONLY if mode == "prepositioned" else PREPOSITIONED_ONLY):
            raise ValueError(f"{pol} has no {mode} plan")
        return v


class DemoCfg(_Strict):
    blocks: list[Literal["val", "test"]] = Field(min_length=1)
    plans: list[DemoPlanCfg] = Field(min_length=1)
    series_basis_points: int = Field(gt=0)
    simplify_counties_deg: float = Field(gt=0)
    simplify_states_deg: float = Field(gt=0)
    coord_decimals: int = Field(ge=3, le=6)
    check_rtol: float = Field(gt=0)
    check_atol_pct: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> DemoCfg:
        keys = [p.key for p in self.plans]
        if len(set(keys)) != len(keys):
            raise ValueError("a plan is listed twice")
        return self


@lru_cache
def load_demo() -> DemoCfg:
    return DemoCfg(**_read("demo.yaml"))
