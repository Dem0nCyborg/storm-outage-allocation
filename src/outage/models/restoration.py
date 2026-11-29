"""Restoration duration given the peak (Phase 5, roadmap 9).

Settings: ``config/models/restoration.yaml``.

What is predicted: hours from a county's peak outage to the first 15-min slot at or below 5% of
the peak (Phase 1 label), GIVEN the peak. The model is scored with the true peak; the decision
layer (Phase 6) calls :func:`predict` with scenario peaks. Deterministic by design (roadmap 9.3):
every model returns a median (what MAE rewards) and a mean restricted to 168h (what expected
customer-hours need).

Labels (:func:`survival_labels`). A label's follow-up ends at the earliest of Phase 1's horizon
(168h or end of data), the next storm's window start in that county (a restoration that runs
past it contains the next storm's damage) and the start of the next split block. A label whose
restoration is not seen before that is right-censored.

Inputs (:func:`build_frame`, :func:`feature_columns`): the Phase 2 ``full`` set, plus

* ``peak_log_frac``  log10 of the peak outage fraction
* ``post_*``         weather in (last event + 6h, last event + 24h], right after the ``fc_*``
  window (perfect-forecast assumption, like ``fc_*``)
* ``hist_rest_*``    this county's restorations that had ENDED before issue time (last 3 years)

Candidates, in order of simplicity (:data:`outage.config.RESTORATION_MODELS`): Kaplan-Meier
median overall / by outage size, Weibull AFT, Cox PH, LightGBM on log hours (censored labels
dropped), LightGBM discrete-time hazard. Each is tuned on its own loss on 2023.

Run ``python -m outage.models.restoration``: fits every candidate (and each one without the
``post_*`` group) on 2019-2022 and writes the 2023 predictions and the tuning table to
``results/metrics/``; ``python -m outage.evaluation.restoration_val`` scores and chooses.
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from outage import paths
from outage.config import RestorationModelCfg, load_restoration

if TYPE_CHECKING:
    from outage.config import LgbmPointCfg

# lightgbm and lifelines are imported where they are used (never together with torch, see
# models/lgbm_point.py).

HORIZON_H = 168.0
GRID_H = np.arange(0.0, HORIZON_H + 0.125, 0.25)  # survival curves live on the 15-min grid
POST_COLUMNS = (
    "post_max_gust",
    "post_hours_gust_ge_35kt",
    "post_total_precip",
    "post_total_snow",
    "post_freezing_precip",
    "post_min_temp",
)
HIST_COLUMNS = ("hist_rest_n_3y", "hist_rest_median_3y")
PEAK_COLUMN = "peak_log_frac"
MIN_PEAK_FRAC = 0.01  # Phase 1 labels exist only from here up; predict() clips to it
PREDICTIONS_VAL = "restoration_predictions_val.parquet"
TUNING_VAL = "restoration_tuning_val.parquet"


# =========================================================================== labels
def survival_labels(
    panel: pd.DataFrame,
    boundary: pd.Timestamp | None = None,
    cfg: RestorationModelCfg | None = None,
) -> pd.DataFrame:
    """Durations T (hours) and event flags E for the restoration_usable rows of `panel`.

    boundary: follow-up stops here too (start of the next split block); None = no block limit.
    Returns a frame indexed like those rows: T, E, reason (restored / horizon / next_storm /
    block). Labels followed for less than ``min_followup_hours`` are dropped.
    """
    cfg = cfg or load_restoration()
    lc = cfg.label
    d = panel.loc[panel["restoration_usable"].astype(bool)]
    h = d["restoration_hours"].to_numpy(dtype=float)
    seen = ~d["restoration_censored"].to_numpy(dtype=bool)

    def hours_until(t) -> np.ndarray:
        return ((t - d["peak_time"]).dt.total_seconds() / 3600).to_numpy(dtype=float)

    next_storm = np.full(len(d), np.inf)
    if lc.censor_at_next_storm:
        trunc = d["truncated"].to_numpy(dtype=bool)
        next_storm[trunc] = hours_until(d["label_end"])[trunc]
    block = np.full(len(d), np.inf)
    if lc.censor_at_block_boundary and boundary is not None:
        block = hours_until(boundary)
    limit = np.minimum(next_storm, block)

    E = seen & (h <= limit)
    T = np.where(E, h, np.minimum(h, limit))
    reason = np.select(
        [E, ~seen & (h <= limit), next_storm <= block],
        ["restored", "horizon", "next_storm"],
        "block",
    )
    out = pd.DataFrame({"T": T, "E": E, "reason": reason}, index=d.index)
    return out.loc[out["T"] >= lc.min_followup_hours]


def known_restorations(panel: pd.DataFrame, cfg: RestorationModelCfg | None = None) -> pd.DataFrame:
    """Every observed restoration (next-storm rule, no block limit) with the time it ENDED.
    The input of the history features: a restoration is known once it has ended."""
    lab = survival_labels(panel, None, cfg)
    lab = lab.loc[lab["E"]]
    d = panel.loc[lab.index]
    return pd.DataFrame(
        {
            "fips": d["fips"].to_numpy(),
            "ended": (d["peak_time"] + pd.to_timedelta(lab["T"], unit="h")).to_numpy(),
            "hours": lab["T"].to_numpy(),
        }
    )


# =========================================================================== features
def restoration_history(rows: pd.DataFrame, known: pd.DataFrame, years: int = 3) -> pd.DataFrame:
    """For each (storm, county) in `rows` (fips, issue_time): count and median hours of this
    county's restorations that ended strictly before issue_time, within the last `years`."""
    by_fips = {f: g.sort_values("ended") for f, g in known.groupby("fips")}
    span = pd.Timedelta(days=365 * years)
    n, med = [], []
    for f, t in zip(rows["fips"], rows["issue_time"], strict=True):
        g = by_fips.get(f)
        if g is None:
            n.append(0)
            med.append(np.nan)
            continue
        k = g.loc[(g["ended"] < t) & (g["ended"] >= t - span), "hours"]
        n.append(len(k))
        med.append(float(k.median()) if len(k) else np.nan)
    return pd.DataFrame({HIST_COLUMNS[0]: n, HIST_COLUMNS[1]: med}, index=rows.index)


def post_weather_features(w: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Weather in (start, end] for one county (hourly Open-Meteo cache indexed by UTC hour)."""
    from outage.features.build import FREEZING_C

    x = w.loc[(w.index > start) & (w.index <= end)]
    out: dict = {"post_weather_hours": len(x)}
    if not len(x):
        return out
    frz = x["temperature_2m"] <= FREEZING_C
    return out | {
        "post_max_gust": x["wind_gusts_10m"].max(),
        "post_hours_gust_ge_35kt": int((x["wind_gusts_10m"] >= 35).sum()),
        "post_total_precip": x["precipitation"].sum(),
        "post_total_snow": x["snowfall"].sum(),
        # liquid precipitation at/below freezing, as fc_freezing_precip (features/build.py)
        "post_freezing_precip": max(
            0.0, x.loc[frz, "precipitation"].sum() - x.loc[frz, "snowfall"].sum() * 10 / 7
        ),
        "post_min_temp": x["temperature_2m"].min(),
    }


def post_weather(panel: pd.DataFrame, cfg: RestorationModelCfg | None = None) -> pd.DataFrame:
    from outage.data.panel import load_weather

    fc = (cfg or load_restoration()).features
    a, b = pd.Timedelta(hours=fc.post_start_h), pd.Timedelta(hours=fc.post_end_h)
    rows = []
    for fips, g in panel.groupby("fips"):
        w = load_weather(fips)
        for idx, last in zip(g.index, g["last_event_utc"], strict=True):
            feats = post_weather_features(w, last + a, last + b) if w is not None else {}
            rows.append({"_row": idx, **feats})
    out = pd.DataFrame(rows).set_index("_row").reindex(panel.index)
    return out.reindex(columns=["post_weather_hours", *POST_COLUMNS])


def build_frame(panel: pd.DataFrame, cfg: RestorationModelCfg | None = None) -> pd.DataFrame:
    """The panel plus the restoration-only inputs (peak, post-storm weather, history)."""
    cfg = cfg or load_restoration()
    df = panel.copy()
    df[PEAK_COLUMN] = np.log10(df["peak_frac"].clip(lower=MIN_PEAK_FRAC))
    df = df.join(post_weather(df, cfg))
    hist = restoration_history(
        df[["fips", "issue_time"]], known_restorations(panel, cfg), cfg.features.history_years
    )
    return df.join(hist)


def feature_columns(
    columns, cfg: RestorationModelCfg | None = None, ablation: bool = False
) -> list[str]:
    """Phase 2 base set (selected on the PANEL's own columns) + peak + post_* + hist_rest_*."""
    from outage.features.tabular import feature_set

    cfg = cfg or load_restoration()
    extra = {PEAK_COLUMN, "post_weather_hours", *POST_COLUMNS, *HIST_COLUMNS}
    base = feature_set([c for c in columns if c not in extra], cfg.features.base_set).columns
    post = [] if ablation else list(POST_COLUMNS)
    return [*base, PEAK_COLUMN, *post, *HIST_COLUMNS]


def size_bin(peak_frac, edges) -> np.ndarray:
    """Index of the outage-size bin; values outside the edges go to the first / last bin."""
    return np.clip(np.digitize(np.asarray(peak_frac, float), edges[1:-1]), 0, len(edges) - 2)


# =========================================================================== curve summaries
def summarize(S: np.ndarray, grid: np.ndarray = GRID_H) -> tuple[np.ndarray, np.ndarray]:
    """(median, restricted mean) of survival curves S (n, len(grid)) with S[:, 0] = 1.

    median: first time S <= 0.5, linearly interpolated between grid points; the horizon if the
    curve never gets there. mean: area under S up to the horizon (trapezoid)."""
    S = np.minimum.accumulate(np.clip(S, 0.0, 1.0), axis=1)  # monotone, whatever the fitter did
    below = S <= 0.5
    j = np.where(below.any(axis=1), below.argmax(axis=1), len(grid))
    med = np.full(len(S), grid[-1])
    ok = (j > 0) & (j < len(grid))
    r = np.flatnonzero(ok)
    s0, s1 = S[r, j[r] - 1], S[r, j[r]]
    frac = np.where(s0 > s1, (s0 - 0.5) / np.where(s0 > s1, s0 - s1, 1), 0.0)
    med[r] = grid[j[r] - 1] + frac * (grid[j[r]] - grid[j[r] - 1])
    med[j == 0] = grid[0]
    mean = np.trapezoid(S, grid, axis=1)
    return med, mean


# =========================================================================== models
@dataclass
class Fitted:
    """A fitted candidate. ``predict(frame)`` -> (median, mean) in hours."""

    name: str
    columns: list[str]
    params: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return PREDICTORS[self.name](self, frame)


# ---------------------------------------------------------------- Kaplan-Meier baselines
def km_curve(T, E, grid: np.ndarray = GRID_H) -> np.ndarray:
    """Kaplan-Meier survival on `grid` (right-continuous step function)."""
    T, E = np.asarray(T, float), np.asarray(E, bool)
    times = np.unique(T[E])
    at_risk = np.array([(T >= t).sum() for t in times])
    events = np.array([((T == t) & E).sum() for t in times])
    surv = np.cumprod(1 - events / at_risk)
    idx = np.searchsorted(times, grid, side="right") - 1
    return np.where(idx >= 0, surv[np.maximum(idx, 0)], 1.0)


def fit_km(name, frame, lab, cfg) -> Fitted:
    if name == "median_all":
        return Fitted(name, [], state={"curves": km_curve(lab["T"], lab["E"])[None, :]})
    b = size_bin(frame.loc[lab.index, "peak_frac"], cfg.size_bins)
    curves = np.stack([km_curve(lab["T"][b == k], lab["E"][b == k])
                       for k in range(len(cfg.size_bins) - 1)])  # fmt: skip
    return Fitted(name, [], state={"curves": curves, "edges": list(cfg.size_bins)})


def predict_km(m: Fitted, frame) -> tuple[np.ndarray, np.ndarray]:
    curves = m.state["curves"]
    k = (
        size_bin(frame["peak_frac"], m.state["edges"])
        if len(curves) > 1
        else np.zeros(len(frame), int)
    )
    return summarize(curves[k])


# ---------------------------------------------------------------- lifelines (AFT, Cox)
@dataclass
class Standardizer:
    """Training medians fill NaN (plus a 0/1 flag per column with any NaN in training), then
    each column is centred and scaled by its training mean / sd. Constant columns are dropped."""

    medians: dict
    flags: list[str]
    mean: dict
    sd: dict

    @classmethod
    def fit(cls, X: pd.DataFrame) -> Standardizer:
        med = X.median().to_dict()
        flags = [c for c in X.columns if X[c].isna().any()]
        Z = cls._raw(X, med, flags)
        sd = Z.std(ddof=0)
        keep = sd.index[sd > 1e-12]
        return cls(med, flags, Z[keep].mean().to_dict(), sd[keep].to_dict())

    @staticmethod
    def _raw(X, med, flags) -> pd.DataFrame:
        Z = X.astype(float).fillna(med)
        for c in flags:
            Z[f"{c}__missing"] = X[c].isna().astype(float)
        return Z

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self._raw(X, self.medians, self.flags)
        cols = list(self.mean)
        return (Z[cols] - pd.Series(self.mean)) / pd.Series(self.sd)


def _lifelines_model(name: str, penalizer: float):
    from lifelines import CoxPHFitter, WeibullAFTFitter

    if name == "weibull_aft":
        return WeibullAFTFitter(penalizer=penalizer)
    return CoxPHFitter(penalizer=penalizer)


def fit_lifelines(name, frame, lab, va_frame, va_lab, columns, cfg) -> tuple[Fitted, pd.DataFrame]:
    """Every penalty in the grid; keeps the best validation log-likelihood (per label)."""
    st = Standardizer.fit(frame.loc[lab.index, columns])
    tr = st.transform(frame.loc[lab.index, columns]).assign(T=lab["T"], E=lab["E"].astype(int))
    va = st.transform(va_frame.loc[va_lab.index, columns]).assign(
        T=va_lab["T"], E=va_lab["E"].astype(int)
    )
    rows, best = [], None
    for p in cfg.linear.penalizer_grid:
        model = _lifelines_model(name, p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(tr, duration_col="T", event_col="E")
            ll = float(model.score(va, scoring_method="log_likelihood"))
        rows.append({"model": name, "param": f"penalizer={p}", "val_loss": -ll})
        if best is None or ll > best[0]:
            best = (ll, p, model)
    _, p, model = best
    fitted = Fitted(name, list(columns), {"penalizer": p}, {"std": st, "model": model})
    return fitted, pd.DataFrame(rows)


def predict_lifelines(m: Fitted, frame) -> tuple[np.ndarray, np.ndarray]:
    Z = m.state["std"].transform(frame[m.columns])
    S = m.state["model"].predict_survival_function(Z, times=GRID_H).to_numpy().T
    S[:, 0] = 1.0
    return summarize(S)


# ---------------------------------------------------------------- LightGBM, log hours
def _lgbm_params(pcfg: LgbmPointCfg):
    from outage.models.lgbm_point import grid_points

    return grid_points(pcfg)


def fit_lgbm_log(frame, lab, va_frame, va_lab, columns, cfg, pcfg) -> tuple[Fitted, pd.DataFrame]:
    """L2 on log(hours), censored labels dropped (roadmap 9.2 step 1). The mean is exp(pred) x
    a smearing factor: mean exp(residual) over leave-one-training-year-out predictions."""
    from outage.models.lgbm_point import fit_one

    tr, va = lab.loc[lab["E"]], va_lab.loc[va_lab["E"]]
    X_tr, X_va = frame.loc[tr.index, columns], va_frame.loc[va.index, columns]
    z_tr, z_va = np.log(tr["T"].to_numpy()), np.log(va["T"].to_numpy())
    rows, best = [], None
    for params in _lgbm_params(pcfg):
        model, loss = fit_one(X_tr, z_tr, X_va, z_va, pcfg, params)
        rows.append({"model": "lgbm_log", "param": str(params), "val_loss": loss,
                     "rounds": model.best_iteration_})  # fmt: skip
        if best is None or loss < best[0]:
            best = (loss, params, model)
    _, params, model = best

    smear = _smearing(frame, tr, columns, pcfg, params, model.best_iteration_)
    fitted = Fitted("lgbm_log", list(columns), {**params, "rounds": model.best_iteration_},
                    {"model": model, "smear": smear})  # fmt: skip
    return fitted, pd.DataFrame(rows)


def _smearing(frame, obs, columns, pcfg, params, rounds) -> float:
    """Mean of exp(residual) over leave-one-year-out predictions of the observed labels `obs`,
    same parameters and number of rounds. exp(prediction) x this is the mean, not the median."""
    from outage.config import load_splits
    from outage.models.lgbm_point import make_model

    X, z = frame.loc[obs.index, columns], np.log(obs["T"].to_numpy())
    first = min(load_splits().time_split.train_years)  # a storm issued Dec 31 2018 joins 2019
    year = frame.loc[obs.index, "issue_time"].dt.year.clip(lower=first)
    if year.nunique() < 2:
        raise ValueError("the smearing factor needs labels from at least two training years")
    resid = np.empty(len(obs))
    for y in np.unique(year):
        held = (year == y).to_numpy()
        m = make_model(pcfg, params).set_params(n_estimators=rounds)
        m.fit(X.loc[~held], z[~held])
        resid[held] = z[held] - m.predict(X.loc[held])
    return float(np.exp(resid).mean())


def predict_lgbm_log(m: Fitted, frame) -> tuple[np.ndarray, np.ndarray]:
    med = np.exp(m.state["model"].predict(frame[m.columns], num_iteration=m.params["rounds"]))
    med = np.clip(med, GRID_H[1], HORIZON_H)
    return med, np.minimum(med * m.state["smear"], HORIZON_H)


# ---------------------------------------------------------------- LightGBM, discrete-time hazard
def expand_hazard(X: pd.DataFrame, T, E, edges) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per (label, time bin at risk). Bin k = (edges[k], edges[k+1]]. A label restored in
    bin k contributes bins 0..k (target 1 in bin k); a label censored at T contributes the bins
    it survived completely (edges[k+1] <= T), all with target 0."""
    T, E, e = np.asarray(T, float), np.asarray(E, bool), np.asarray(edges, float)
    k_event = np.searchsorted(e, T, side="left") - 1  # T in (e[k], e[k+1]]
    n_bins = np.where(E, k_event + 1, np.searchsorted(e, T, side="right") - 1)
    rep = np.repeat(np.arange(len(T)), n_bins)
    k = np.concatenate([np.arange(n) for n in n_bins]) if len(T) else np.array([], int)
    y = (E[rep] & (k == k_event[rep])).astype(int)
    Xl = X.iloc[rep].reset_index(drop=True)
    Xl["hazard_bin"] = k
    return Xl, y


def hazard_curves(h: np.ndarray, edges, grid: np.ndarray = GRID_H) -> np.ndarray:
    """Survival on `grid` from per-bin hazards h (n, K), constant hazard rate inside a bin."""
    e = np.asarray(edges, float)
    h = np.clip(h, 1e-9, 1 - 1e-9)
    S_edge = np.hstack([np.ones((len(h), 1)), np.cumprod(1 - h, axis=1)])
    k = np.clip(np.searchsorted(e, grid, side="left") - 1, 0, len(e) - 2)
    frac = (grid - e[k]) / (e[k + 1] - e[k])
    S = S_edge[:, k] * (1 - h[:, k]) ** frac
    S[:, grid <= 0] = 1.0
    return S


def fit_lgbm_hazard(
    frame, lab, va_frame, va_lab, columns, cfg, pcfg
) -> tuple[Fitted, pd.DataFrame]:
    import lightgbm as lgb

    edges = cfg.hazard.bin_edges_h
    X_tr, y_tr = expand_hazard(frame.loc[lab.index, columns], lab["T"], lab["E"], edges)
    X_va, y_va = expand_hazard(va_frame.loc[va_lab.index, columns], va_lab["T"], va_lab["E"], edges)
    rows, best = [], None
    for params in _lgbm_params(pcfg):
        model = lgb.LGBMClassifier(
            objective="binary", n_estimators=pcfg.max_rounds, random_state=pcfg.seed,
            deterministic=True, force_row_wise=True, verbose=-1, **pcfg.fixed, **params,
        )  # fmt: skip
        stop = lgb.early_stopping(pcfg.early_stopping_rounds, verbose=False)
        model.fit(
            X_tr, y_tr, eval_X=X_va, eval_y=y_va, eval_metric="binary_logloss", callbacks=[stop]
        )
        loss = float(model.best_score_["valid_0"]["binary_logloss"])
        rows.append({"model": "lgbm_hazard", "param": str(params), "val_loss": loss,
                     "rounds": model.best_iteration_})  # fmt: skip
        if best is None or loss < best[0]:
            best = (loss, params, model)
    _, params, model = best
    fitted = Fitted("lgbm_hazard", list(columns), {**params, "rounds": model.best_iteration_},
                    {"model": model, "edges": list(edges)})  # fmt: skip
    return fitted, pd.DataFrame(rows)


def predict_lgbm_hazard(m: Fitted, frame) -> tuple[np.ndarray, np.ndarray]:
    edges = m.state["edges"]
    K = len(edges) - 1
    X = frame[m.columns].reset_index(drop=True)
    Xl = X.iloc[np.repeat(np.arange(len(X)), K)].reset_index(drop=True)
    Xl["hazard_bin"] = np.tile(np.arange(K), len(X))
    h = m.state["model"].predict_proba(Xl, num_iteration=m.params["rounds"])[:, 1]
    return summarize(hazard_curves(h.reshape(len(X), K), edges))


PREDICTORS = {
    "median_all": predict_km,
    "median_by_size": predict_km,
    "weibull_aft": predict_lifelines,
    "cox_ph": predict_lifelines,
    "lgbm_log": predict_lgbm_log,
    "lgbm_hazard": predict_lgbm_hazard,
}


def fit(name, frame, lab, va_frame, va_lab, columns, cfg, pcfg) -> tuple[Fitted, pd.DataFrame]:
    """Fit candidate `name` on (frame, lab), tuned on (va_frame, va_lab). Returns the model and
    its tuning rows (empty for the Kaplan-Meier baselines, which have nothing to tune)."""
    if name in ("median_all", "median_by_size"):
        return fit_km(name, frame, lab, cfg), pd.DataFrame()
    if name in ("weibull_aft", "cox_ph"):
        return fit_lifelines(name, frame, lab, va_frame, va_lab, columns, cfg)
    if name == "lgbm_log":
        return fit_lgbm_log(frame, lab, va_frame, va_lab, columns, cfg, pcfg)
    if name == "lgbm_hazard":
        return fit_lgbm_hazard(frame, lab, va_frame, va_lab, columns, cfg, pcfg)
    raise KeyError(name)


def frozen_params(tuning: pd.DataFrame) -> dict[str, dict]:
    """The settings each candidate was tuned to on 2023 (lowest validation loss per model key in
    ``restoration_tuning_val.parquet``): {key: {"penalizer": p} or {**lgbm params, "rounds": n}}."""
    import ast

    out = {}
    for key, g in tuning.groupby("model", sort=False):
        best = g.loc[g["val_loss"].idxmin()]
        name, value = best["param"].split("=", 1) if "=" in best["param"] else (None, None)
        if name == "penalizer":
            out[key] = {"penalizer": float(value)}
        else:
            out[key] = {**ast.literal_eval(best["param"]), "rounds": int(best["rounds"])}
    return out


def fit_fixed(name, frame, lab, columns, cfg, pcfg, params: dict) -> Fitted:
    """Refit candidate `name` with frozen settings and no validation block (the one-time test:
    LightGBM runs exactly the number of rounds early stopping chose on 2023)."""
    if name in ("median_all", "median_by_size"):
        return fit_km(name, frame, lab, cfg)
    X = frame.loc[lab.index, columns]
    if name in ("weibull_aft", "cox_ph"):
        st = Standardizer.fit(X)
        tr = st.transform(X).assign(T=lab["T"], E=lab["E"].astype(int))
        model = _lifelines_model(name, params["penalizer"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(tr, duration_col="T", event_col="E")
        return Fitted(name, list(columns), dict(params), {"std": st, "model": model})
    grid = {k: v for k, v in params.items() if k != "rounds"}
    if name == "lgbm_log":
        from outage.models.lgbm_point import make_model

        obs = lab.loc[lab["E"]]
        model = make_model(pcfg, grid).set_params(n_estimators=params["rounds"])
        model.fit(frame.loc[obs.index, columns], np.log(obs["T"].to_numpy()))
        smear = _smearing(frame, obs, columns, pcfg, grid, params["rounds"])
        return Fitted(name, list(columns), dict(params), {"model": model, "smear": smear})
    if name == "lgbm_hazard":
        import lightgbm as lgb

        Xl, y = expand_hazard(X, lab["T"], lab["E"], cfg.hazard.bin_edges_h)
        model = lgb.LGBMClassifier(
            objective="binary", n_estimators=params["rounds"], random_state=pcfg.seed,
            deterministic=True, force_row_wise=True, verbose=-1, **pcfg.fixed, **grid,
        )  # fmt: skip
        model.fit(Xl, y)
        return Fitted(
            name, list(columns), dict(params), {"model": model, "edges": cfg.hazard.bin_edges_h}
        )
    raise KeyError(name)


def predict(model: Fitted, frame: pd.DataFrame, peak_frac=None) -> tuple[np.ndarray, np.ndarray]:
    """(median, mean) hours. `peak_frac` replaces the frame's peaks (Phase 6 scenarios); peaks
    below 1% (no Phase 1 label exists there) are clipped to 1%."""
    if peak_frac is not None:
        frame = frame.copy()
        p = np.clip(np.asarray(peak_frac, dtype=float), MIN_PEAK_FRAC, 1.0)
        frame["peak_frac"] = p
        frame[PEAK_COLUMN] = np.log10(p)
    return model.predict(frame)


# =========================================================================== storage
def model_dir():
    return paths.MODELS_DIR / "restoration"


def save_model(model: Fitted, path, config_hash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "config_hash": config_hash}, f)


def load_model(path, config_hash: str | None = None) -> Fitted:
    with open(path, "rb") as f:
        d = pickle.load(f)
    if config_hash is not None and d["config_hash"] != config_hash:
        raise ValueError(f"{path} was fitted under config {d['config_hash']}, now {config_hash}")
    return d["model"]


def input_hash() -> str:
    from outage.config import config_hash, load_features, load_lgbm_point, load_splits

    return config_hash(load_restoration(), load_splits(), load_features(), load_lgbm_point())


# =========================================================================== experiment
def fit_all(frame: pd.DataFrame, tr_rows, va_rows, boundaries, cfg=None, pcfg=None, log=print):
    """Fit every candidate (and, for the non-baselines, its no-post_* ablation) on tr_rows,
    tuned on va_rows. boundaries: (train follow-up end, validation follow-up end).
    Returns ({name: Fitted}, tuning table, train labels, validation labels)."""
    import time

    from outage.config import load_lgbm_point

    cfg, pcfg = cfg or load_restoration(), pcfg or load_lgbm_point()
    tr, va = frame.iloc[tr_rows], frame.iloc[va_rows]
    lab_tr = survival_labels(tr, boundaries[0], cfg)
    lab_va = survival_labels(va, boundaries[1], cfg)
    models, tuning = {}, []
    for ablation in (False, True):
        cols = feature_columns(frame.columns, cfg, ablation=ablation)
        for name in cfg.models:
            if ablation and name.startswith("median_"):
                continue
            key = f"{name}__no_post" if ablation else name
            t0 = time.perf_counter()
            m, t = fit(name, tr, lab_tr, va, lab_va, cols, cfg, pcfg)
            models[key] = m
            if len(t):
                tuning.append(t.assign(model=key))
            log(f"  {key:<24} {time.perf_counter() - t0:6.1f}s  {m.params}")
    return models, pd.concat(tuning, ignore_index=True), lab_tr, lab_va


def prediction_table(frame, lab, models, forecast_peak=None) -> pd.DataFrame:
    """One row per label: keys, T, E, and every model's median / mean. With `forecast_peak`
    (aligned to lab.index), also each main model's median with that peak in place of the true
    one (`<model>__fcpeak`)."""
    d = frame.loc[lab.index]
    out = pd.DataFrame(
        {
            "storm_id": d["storm_id"].to_numpy(),
            "fips": d["fips"].to_numpy(),
            "issue_time": d["issue_time"].to_numpy(),
            "peak_frac": d["peak_frac"].to_numpy(),
            "peak_customers_out": d["peak_customers_out"].to_numpy(),
            "peak_spiky": d["peak_spiky"].to_numpy(dtype=bool),
            "T": lab["T"].to_numpy(),
            "E": lab["E"].to_numpy(dtype=bool),
            "reason": lab["reason"].to_numpy(),
        }
    )
    for key, m in models.items():
        med, mean = m.predict(d)
        out[f"{key}__median"], out[f"{key}__mean"] = med, mean
        if forecast_peak is not None and "__" not in key:
            out[f"{key}__fcpeak"] = predict(m, d, forecast_peak)[0]
    return out


def forecast_median_peak(rows: pd.DataFrame, file: str, column: str) -> np.ndarray:
    """The declared Phase 3 forecast median for (storm_id, fips) rows, from a results file."""
    q = pd.read_parquet(paths.METRICS_DIR / file, columns=["storm_id", "fips", column])
    got = rows[["storm_id", "fips"]].merge(q, on=["storm_id", "fips"], how="left", validate="1:1")
    if got[column].isna().any():
        raise ValueError(f"{got[column].isna().sum()} rows have no forecast in {file}")
    return got[column].to_numpy()


FORECAST_FILE_VAL = "quantile_ensemble_predictions_val.parquet"
FORECAST_COLUMN = "lgbmq_full_log_qavg_cp@0.5"  # declared Phase 3 model, median


def main() -> None:
    from outage.config import load_splits
    from outage.evaluation.splits import time_split

    cfg = load_restoration()
    sc = load_splits().time_split
    panel = pd.read_parquet(paths.PANEL)
    print("building restoration inputs (post-storm weather, history) ...")
    frame = build_frame(panel, cfg)
    s = time_split(frame)
    tz = frame["issue_time"].dt.tz
    bounds = (
        pd.Timestamp(min(sc.val_years), 1, 1, tz=tz),
        pd.Timestamp(min(sc.test_years), 1, 1, tz=tz),
    )
    print("fitting on 2019-2022, tuning on 2023:")
    models, tuning, lab_tr, lab_va = fit_all(frame, s.train, s.val, bounds, cfg)
    h = input_hash()
    fpeak = forecast_median_peak(frame.loc[lab_va.index], FORECAST_FILE_VAL, FORECAST_COLUMN)
    pred = prediction_table(frame, lab_va, models, fpeak)
    m = paths.METRICS_DIR
    pred.assign(config_hash=h).to_parquet(m / PREDICTIONS_VAL, index=False)
    tuning.assign(config_hash=h).to_parquet(m / TUNING_VAL, index=False)
    for key, mod in models.items():
        save_model(mod, model_dir() / f"train_{key}.pkl", h)

    print(f"\nlabels: train {len(lab_tr)} ({(~lab_tr['E']).sum()} censored: "
          f"{lab_tr['reason'].value_counts().to_dict()}), "
          f"val {len(lab_va)} ({(~lab_va['E']).sum()} censored)")  # fmt: skip
    miss = frame.loc[lab_tr.index, "post_weather_hours"]
    print(f"post-storm weather hours (train labels): min {miss.min():.0f}, "
          f"share < 18h {(miss < 18).mean():.2%}")  # fmt: skip
    print(f"wrote {PREDICTIONS_VAL}, {TUNING_VAL} (config {h})")


if __name__ == "__main__":
    # run through the package module, so pickled models refer to outage.models.restoration and
    # not to __main__ (they could not be loaded from anywhere else)
    from outage.models import restoration

    restoration.main()
