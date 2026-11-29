"""Everything the decision layer needs for one block of storms (2023 or 2024), per storm.

For every storm with 2+ counties (rows in FIPS order, as the Phase 4 sampler returns them):

* customers, the true peaks, and each policy's peaks: the population rule (every county a
  typical outage), the Phase 2 point forecast, the Phase 3 forecast median, and 1,000 scenarios
  from the Phase 3 marginals, independent and through the Phase 4 copula (the same normal draws
  for both, Phase 4's common random numbers)
* restoration hours as a function of the peak, per county and restoration model: the Phase 5
  model's mean on a log grid of peaks (1%..100%), interpolated for any scenario peak. The hours
  depend on the scenario's peak only through ``peak_log_frac`` (every other input is fixed for a
  county in a storm), so this is exact up to the interpolation (checked in the tests)
* observed restoration hours where an uncensored label exists (truth sensitivity)

Blocks: ``val`` = 2023 storms with models fitted on 2019-2022; ``test`` = 2024 storms with the
refits on 2019-2023. Every input file's config hash is checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from outage import paths
from outage.config import DecisionCfg, load_decision

FORECAST_FILES = {
    "val": ("quantile_ensemble_predictions_val.parquet", "predictions_val.parquet"),
    "test": ("quantile_predictions_test.parquet", "predictions_test.parquet"),
}
COPULA_FITS = {"val": "fit_train_random.npz", "test": "fit_final_random.npz"}
RESTORATION_PREFIX = {"val": "train", "test": "final"}
MIN_PEAK = 0.01  # restoration labels (and the Phase 5 model) start here; predict() clips to it


@dataclass
class Storm:
    storm_id: str
    fips: np.ndarray
    customers: np.ndarray
    true_peak: np.ndarray
    peaks: dict[str, np.ndarray]  # policy -> (S, n) peak fractions (S = 1 for point policies)
    median_peak: np.ndarray  # Phase 3 forecast median: sets the storm's budget
    curves: dict[str, np.ndarray]  # restoration model -> (n, G) mean hours on PEAK_GRID
    observed_hours: np.ndarray  # nan where no uncensored label
    storm_type: str
    meta: dict = field(default_factory=dict)
    quantiles: np.ndarray | None = None  # (n, k) Phase 3 corrected quantiles (dist_exact)
    taus: tuple = ()

    @property
    def n(self) -> int:
        return len(self.fips)


def peak_grid(g: int) -> np.ndarray:
    return np.linspace(np.log10(MIN_PEAK), 0.0, g)


def hours_at(curves: np.ndarray, peak, g: int) -> np.ndarray:
    """Interpolated hours (.., n) for peaks (.., n): curves (n, G) on the log grid."""
    grid = peak_grid(g)
    lp = np.log10(np.clip(np.asarray(peak, float), MIN_PEAK, 1.0))
    lp2 = np.atleast_2d(lp)
    out = np.column_stack([np.interp(lp2[:, i], grid, curves[i]) for i in range(curves.shape[0])])
    return out.reshape(lp.shape)


def exact_percentile_peaks(Q, taus, m: int) -> np.ndarray:
    """(m, n): each county's quantile function at the midpoints of m equal percentile bins (the
    same percentile for every county). Averaging over these rows is a quadrature of each
    county's own distribution, the limit of the scenario average with infinitely many draws;
    only usable where the dependence between counties does not matter (pre-positioned mode)."""
    from outage.models.copula import quantile_values

    u = (np.arange(m) + 0.5) / m
    return np.clip(quantile_values(Q, taus, np.repeat(u[:, None], Q.shape[0], axis=1)), 0, 1)


def restoration_curves(model, frame: pd.DataFrame, g: int, chunk: int = 20000) -> np.ndarray:
    """(rows, G) mean hours of `model` for every row of `frame` at every grid peak."""
    from outage.models import restoration as R

    grid = 10 ** peak_grid(g)
    rep = frame.iloc[np.repeat(np.arange(len(frame)), g)].reset_index(drop=True)
    peaks = np.tile(grid, len(frame))
    means = np.empty(len(rep))
    for s in range(0, len(rep), chunk):
        means[s : s + chunk] = R.predict(model, rep.iloc[s : s + chunk], peaks[s : s + chunk])[1]
    return means.reshape(len(frame), g)


def training_constants(panel: pd.DataFrame, cfg: DecisionCfg) -> dict[str, float]:
    """local_capacity and customers_per_crew from the 2019-2022 rows (config rules)."""
    from outage.evaluation.splits import time_split

    tr = panel.iloc[time_split(panel).train]
    lab = tr[tr["restoration_usable"].astype(bool)]
    lam = (
        float(lab["peak_frac"].median())
        if cfg.local_capacity == "train_median_label"
        else float(cfg.local_capacity)
    )
    g = tr.groupby("storm_id").agg(n=("fips", "size"), out=("peak_customers_out", "sum"))
    cpc = (
        float(g.loc[g["n"] >= cfg.min_counties, "out"].median() / 20.0)
        if cfg.customers_per_crew == "train_median_storm_20"
        else float(cfg.customers_per_crew)
    )
    return {"local_capacity": lam, "customers_per_crew": cpc}


def _forecasts(block: str, cfg: DecisionCfg):
    from outage.config import load_lgbm_quantile
    from outage.models import copula as cop

    qcfg = load_lgbm_quantile()
    qfile, pfile = FORECAST_FILES[block]
    m = paths.METRICS_DIR
    q = pd.read_parquet(m / qfile)
    if block == "val":
        cop.check_hash(q, qfile)
    else:
        from outage.evaluation.final_test_copula import test_hash

        if set(q["config_hash"]) != {test_hash()}:
            raise RuntimeError(f"{qfile} does not carry the Phase 3 test config hash")
    pt = pd.read_parquet(m / pfile, columns=["storm_id", "fips", cfg.point_model, "config_hash"])
    qc = cop.qcols(cfg.marginal, qcfg.quantiles)
    df = q[["storm_id", "fips", "issue_time", "peak_frac", *qc]].reset_index(drop=True)
    df[qc] = df[qc].astype(float)
    df = df.merge(
        pt.drop(columns="config_hash"), on=["storm_id", "fips"], how="left", validate="1:1"
    )
    if df[cfg.point_model].isna().any():
        raise ValueError(f"{pfile} lacks point forecasts for some {qfile} rows")
    return df, qc, list(qcfg.quantiles)


def load_block(block: str, cfg: DecisionCfg | None = None, log=print) -> tuple[list[Storm], dict]:
    """All storms of a block with 2+ counties, and the training constants."""
    from outage.config import config_hash, load_copula, load_lgbm_quantile, load_splits
    from outage.evaluation.splits import time_split
    from outage.models import copula as cop
    from outage.models import restoration as R

    if block not in FORECAST_FILES:
        raise ValueError(block)
    cfg = cfg or load_decision()
    ccfg = load_copula()
    panel = pd.read_parquet(paths.PANEL)
    consts = training_constants(panel, cfg)
    df, qc, taus = _forecasts(block, cfg)
    multi = df.groupby("storm_id")["fips"].transform("size") >= cfg.min_counties
    df = df[multi].reset_index(drop=True)

    # copula fit (Phase 4) for this block
    h = config_hash(ccfg, load_lgbm_quantile())
    fips_order, Rm = cop.load_fit(cop.fit_dir() / COPULA_FITS[block], h)
    if fips_order != cop.county_distances()[0]:
        raise RuntimeError("copula fit's county order differs from county_ref")

    # restoration inputs and models (Phase 5)
    log("building restoration inputs (post-storm weather, history) ...")
    frame = R.build_frame(panel)
    key = pd.MultiIndex.from_frame(frame[["storm_id", "fips"]])
    pos = pd.Series(np.arange(len(frame)), index=key)
    rows = pos.loc[pd.MultiIndex.from_frame(df[["storm_id", "fips"]])].to_numpy()
    fr = frame.iloc[rows]
    if not np.allclose(fr["peak_frac"].to_numpy(), df["peak_frac"].to_numpy(), equal_nan=True):
        raise ValueError("panel and forecast files disagree on the true peaks")
    rh = R.input_hash()
    curves = {}
    for name in (cfg.restoration_model, cfg.restoration_sensitivity):
        path = R.model_dir() / f"{RESTORATION_PREFIX[block]}_{name}.pkl"
        log(f"restoration curves: {path.name}")
        curves[name] = restoration_curves(R.load_model(path, rh), fr, cfg.restoration_peak_grid)

    # observed hours (uncensored labels of this block, same rules as Phase 5)
    sc = load_splits().time_split
    tz = frame["issue_time"].dt.tz
    s = time_split(frame)
    blk_rows = s.val if block == "val" else time_split(frame, final=True).test
    boundary = pd.Timestamp(min(sc.test_years), 1, 1, tz=tz) if block == "val" else None
    lab = R.survival_labels(frame.iloc[blk_rows], boundary, R.load_restoration())
    obs = pd.Series(np.where(lab["E"], lab["T"], np.nan), index=lab.index)
    observed = obs.reindex(fr.index).to_numpy(float)

    ref = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    cust = df["fips"].map(ref).to_numpy(float)
    if np.isnan(cust).any():
        raise KeyError("counties without a customer count")
    stype = fr["fc_storm_type"].astype(str).to_numpy()

    log("sampling scenarios (independent and copula, common random numbers) ...")
    sn = ccfg.scenarios
    sampled = {}
    for policy, struct in (
        ("dist_independent", "independent"),
        ("dist_copula", cfg.copula_structure),
    ):
        for sid, r, X in cop.storm_scenarios(df, qc, taus, Rm[struct], fips_order, sn.n, sn.seed):
            sampled.setdefault(sid, {"rows": r})[policy] = np.clip(X, 0.0, 1.0)

    med_col = f"{cfg.marginal}@0.5"
    storms = []
    for sid in sorted(sampled):
        r = sampled[sid]["rows"]
        fips_r = df["fips"].to_numpy()[r]
        n = len(r)
        types, counts = np.unique(stype[r], return_counts=True)
        st = Storm(
            storm_id=sid,
            fips=fips_r,
            customers=cust[r],
            true_peak=df["peak_frac"].to_numpy(float)[r],
            peaks={
                "population": np.full((1, n), consts["local_capacity"]),
                "point_lgbm": np.clip(df[cfg.point_model].to_numpy(float)[r], 0, 1)[None],
                "point_median": np.clip(df[med_col].to_numpy(float)[r], 0, 1)[None],
                "dist_independent": sampled[sid]["dist_independent"],
                "dist_copula": sampled[sid]["dist_copula"],
            },
            median_peak=np.clip(df[med_col].to_numpy(float)[r], 0, 1),
            curves={k: v[r] for k, v in curves.items()},
            observed_hours=observed[r],
            storm_type=str(types[np.argmax(counts)]),
            quantiles=df[qc].to_numpy(float)[r],
            taus=tuple(taus),
        )
        if "dist_exact" in cfg.policies:
            st.peaks["dist_exact"] = exact_percentile_peaks(
                st.quantiles, taus, cfg.exact_quadrature_points
            )
        storms.append(st)
    log(
        f"{block}: {len(storms)} storms with {cfg.min_counties}+ counties, "
        f"{sum(s.n for s in storms)} county rows"
    )
    return storms, consts
