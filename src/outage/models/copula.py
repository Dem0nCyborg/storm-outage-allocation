"""Gaussian copula over counties (Phase 4, roadmap 8).

The Phase 3 forecasts say how bad each county could get; the copula says whether counties get
hit *together*. It is fitted on the percentile (PIT value) of every training outcome under a
forecast that did not see it, mapped to a standard normal score:

    u_i = F_i(y_i)          F_i = county i's predictive CDF for this storm
    z_i = Phi^-1(u_i)       correlated across the counties of one storm -> Sigma

and sampled by drawing z ~ N(0, Sigma) for a storm's counties and pushing Phi(z) back through
each county's quantile function. The marginals are untouched by construction: only how the
counties move together changes.

**Forecasts used for fitting** (``training_pits``): the out-of-fold training quantiles of the
declared model (leave-one-year-out over 2019-2022, ``models/lgbm_quantile/oof_train.parquet``),
conformal-corrected on the scale Phase 3 chose, with each year's shift fitted on the OTHER
training years (``loyo_corrected``), so that no training outcome is scored by a correction fitted
on itself. 2023 and 2024 are not used here.

**Percentiles from 8 quantile levels** (``pit_bounds``): the quantile function is piecewise
linear between the levels and flat beyond the outermost ones (``evaluation/crps.py``), i.e. it
puts a mass of 5% at its 5% quantile and 1% at its 99% quantile. Where the outcome falls on a
flat part -- below the 5% quantile, above the 99% quantile, or on a tie such as a forecast of
exactly zero -- the forecast only says the percentile lies in an interval [lo, hi]. ``pit`` then
draws uniformly in [lo, hi] (``random``; exactly uniform PITs if the forecast is calibrated) or
takes the midpoint (``mid``, the sensitivity check). Outside flat parts lo = hi.

Run: ``python -m outage.models.copula`` (``make copula``). Writes
results/metrics/copula_pit_train.parquet (calibration of the corrected out-of-fold forecasts,
per year: the expected share of PITs below each level, and how many outcomes fall on flat parts).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from outage import paths
from outage.evaluation import conformal as cp

OOF_FILE = paths.MODELS_DIR / "lgbm_quantile" / "oof_train.parquet"
SHIFTS_FILE = paths.METRICS_DIR / "conformal_shifts_val.parquet"
PIT_FILE = "copula_pit_train.parquet"


def qcols(model: str, taus) -> list[str]:
    """Column names of a model's quantiles in the Phase 3 files (``<model>@<tau>``)."""
    return [f"{model}@{t}" for t in taus]


# ---------------------------------------------------------------- percentiles (PIT)
def pit_bounds(y, Q, taus) -> tuple[np.ndarray, np.ndarray]:
    """Interval [lo, hi] of percentiles consistent with outcome y under each row's forecast.

    The forecast's quantile function is extended flat to tau = 0 and tau = 1 (knots
    0, taus..., 1 with values Q_1, Q..., Q_k). The outcome is first clipped into [Q_1, Q_k] (an
    outcome below the 5% quantile sits on the forecast's 5% mass there), then
        lo = inf{tau : Q(tau) >= y},    hi = sup{tau : Q(tau) <= y}.
    On a strictly increasing segment lo = hi = the linear-interpolation inverse.
    Q: (n, k) quantiles in the order of taus (sorted per row here)."""
    y = np.asarray(y, dtype=float)
    Q = np.sort(np.asarray(Q, dtype=float), axis=1)
    taus = np.asarray(taus, dtype=float)
    if Q.ndim != 2 or Q.shape != (len(y), len(taus)):
        raise ValueError(f"Q must be (n_rows, n_taus) = ({len(y)}, {len(taus)}), got {Q.shape}")
    if np.any(np.diff(taus) <= 0) or taus[0] <= 0 or taus[-1] >= 1:
        raise ValueError("taus must be strictly increasing inside (0, 1)")
    n = len(y)
    t = np.concatenate([[0.0], taus, [1.0]])
    V = np.column_stack([Q[:, 0], Q, Q[:, -1]])
    yc = np.clip(y, Q[:, 0], Q[:, -1])
    K = V.shape[1]
    rows = np.arange(n)

    def _interp(j):  # tau on segment (j - 1, j) where V[j - 1] < yc <= V[j] or similar
        v0, v1 = V[rows, j - 1], V[rows, j]
        w = np.divide(yc - v0, v1 - v0, out=np.zeros(n), where=v1 > v0)
        return t[j - 1] + np.clip(w, 0.0, 1.0) * (t[j] - t[j - 1])

    j_lo = (V < yc[:, None]).sum(axis=1)  # first knot with V >= yc
    lo = np.where(j_lo == 0, 0.0, _interp(np.maximum(j_lo, 1)))
    j_hi = (V <= yc[:, None]).sum(axis=1)  # first knot with V > yc (K: none)
    hi = np.where(j_hi >= K, 1.0, _interp(np.clip(j_hi, 1, K - 1)))
    return lo, np.maximum(hi, lo)


def pit(lo, hi, tails: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """One percentile per row from its interval: uniform draw (``random``) or midpoint (``mid``)."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if tails == "mid":
        return (lo + hi) / 2
    if tails == "random":
        if rng is None:
            raise ValueError("tails='random' needs a random generator")
        return lo + rng.random(len(lo)) * (hi - lo)
    raise ValueError(f"unknown tails rule {tails!r}; expected 'random' or 'mid'")


def normal_scores(u, clip: float) -> np.ndarray:
    """Standard normal scores Phi^-1(u), with u clipped to (clip, 1 - clip)."""
    return stats.norm.ppf(np.clip(np.asarray(u, dtype=float), clip, 1 - clip))


def expected_below(lo, hi, taus) -> np.ndarray:
    """P(PIT <= tau) per row and level when the PIT is uniform on [lo, hi] (a point if lo = hi).
    Its mean over rows is the exact expected coverage of the randomized PIT. (n, len(taus))."""
    lo, hi = np.asarray(lo, dtype=float)[:, None], np.asarray(hi, dtype=float)[:, None]
    taus = np.asarray(taus, dtype=float)[None, :]
    width = hi - lo
    frac = np.divide(taus - lo, width, out=np.zeros(np.broadcast(taus, width).shape),
                     where=width > 0)  # fmt: skip
    return np.where(width > 0, np.clip(frac, 0.0, 1.0), (lo <= taus).astype(float))


# ---------------------------------------------------------------- corrected training forecasts
def loyo_corrected(y, Q, folds, taus, scale: str, eps: float) -> np.ndarray:
    """Conformal-corrected quantiles where each fold's rows get shifts fitted on the other folds."""
    y, Q, folds = np.asarray(y, dtype=float), np.asarray(Q, dtype=float), np.asarray(folds)
    if len(np.unique(folds)) < 2:
        raise ValueError("leave-one-year-out correction needs at least two folds")
    out = np.empty_like(Q)
    for f in np.unique(folds):
        m = folds == f
        out[m] = cp.apply_shifts(Q[m], cp.shifts(y[~m], Q[~m], taus, scale, eps), scale, eps)
    return out


def chosen_scale(shifts: pd.DataFrame, model: str) -> tuple[str, np.ndarray]:
    """Phase 3's conformal scale for `model` and the shifts it fitted on all training years."""
    s = shifts[(shifts["model"] == model) & shifts["chosen"]].sort_values("tau")
    if s.empty or s["scale"].nunique() != 1:
        raise RuntimeError(f"no unique chosen conformal scale for {model} in {SHIFTS_FILE.name}")
    return str(s["scale"].iloc[0]), s["shift"].to_numpy()


def training_pits(oof: pd.DataFrame, shifts: pd.DataFrame, cfg=None, qcfg=None) -> pd.DataFrame:
    """Percentile interval [lo, hi] of every training outcome under its corrected out-of-fold
    forecast. Returns the key columns, ``fold``, ``lo``, ``hi`` and the corrected quantiles.

    Also checks that the shifts Phase 3 stored are exactly what the out-of-fold file gives when
    all training years are pooled, so the two files belong together."""
    from outage.config import load_copula, load_lgbm_quantile

    cfg = cfg or load_copula()
    qcfg = qcfg or load_lgbm_quantile()
    taus = list(qcfg.quantiles)
    model = cfg.base_model
    cols = qcols(model, taus)
    missing = [c for c in cols if c not in oof.columns]
    if missing:
        raise KeyError(f"out-of-fold file lacks {missing[:3]}... (rerun `make quantile`)")
    scale, stored = chosen_scale(shifts, model)
    y = oof[qcfg.target].to_numpy(float)
    Q = oof[cols].to_numpy(float)
    pooled = cp.shifts(y, Q, taus, scale, qcfg.log_eps)
    if not np.allclose(pooled, stored, rtol=0, atol=1e-9):
        raise RuntimeError("stored conformal shifts do not match the out-of-fold file; "
                           "rerun `make quantile`")  # fmt: skip
    Qc = loyo_corrected(y, Q, oof["fold"].to_numpy(), taus, scale, qcfg.log_eps)
    lo, hi = pit_bounds(y, Qc, taus)
    out = oof[["storm_id", "fips", "issue_time", qcfg.target, "fold"]].reset_index(drop=True)
    out = out.assign(lo=lo, hi=hi)
    return pd.concat([out, pd.DataFrame(Qc, columns=qcols(cfg.marginal, taus))], axis=1)


def pit_check(pits: pd.DataFrame, taus) -> pd.DataFrame:
    """Per fold and overall: expected share of PITs below each level (should equal the level),
    and the share of outcomes on a flat part (below the lowest / above the highest quantile,
    or on a tie inside)."""
    taus = list(taus)
    rows = []
    for fold, g in [*pits.groupby("fold"), ("all", pits)]:
        lo, hi = g["lo"].to_numpy(), g["hi"].to_numpy()
        below = expected_below(lo, hi, taus).mean(axis=0)
        flat = hi > lo
        rows.append(
            {"fold": str(fold), "n_rows": len(g), "n_storms": g["storm_id"].nunique(),
             **{f"below_{t}": float(b) for t, b in zip(taus, below, strict=True)},
             "mean_abs_gap": float(np.mean(np.abs(below - np.asarray(taus)))),
             "flat_low": float(np.mean(flat & (lo == 0))),
             "flat_high": float(np.mean(flat & (hi == 1))),
             "flat_inside": float(np.mean(flat & (lo > 0) & (hi < 1)))}
        )  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- entry point
def input_hash() -> str:
    """Config hash the Phase 3 files must carry (same recipe as models/quantile.py)."""
    from outage.config import (
        config_hash,
        load_evaluation,
        load_features,
        load_lgbm_quantile,
        load_splits,
    )

    return config_hash(load_splits(), load_features(), load_lgbm_quantile(), load_evaluation())


def check_hash(df: pd.DataFrame, what: str) -> None:
    got, now = set(df["config_hash"]), input_hash()
    if got != {now}:
        raise RuntimeError(f"{what} has config hash {sorted(got)}, current config is {now}: "
                           "rerun `make quantile`")  # fmt: skip


def main() -> None:
    from outage.config import config_hash, load_copula, load_lgbm_quantile

    cfg, qcfg = load_copula(), load_lgbm_quantile()
    oof, shifts = pd.read_parquet(OOF_FILE), pd.read_parquet(SHIFTS_FILE)
    check_hash(oof, OOF_FILE.name)
    check_hash(shifts, SHIFTS_FILE.name)
    pits = training_pits(oof, shifts, cfg, qcfg)
    check = pit_check(pits, qcfg.quantiles)
    h = config_hash(cfg, qcfg)
    check.assign(config_hash=h).to_parquet(paths.METRICS_DIR / PIT_FILE, index=False)

    pd.set_option("display.width", 160)
    show = check.copy()
    for c in show.columns:
        if c.startswith(("below_", "flat_")) or c == "mean_abs_gap":
            show[c] = (100 * show[c]).round(1)
    print(f"Corrected out-of-fold forecasts of {cfg.marginal}, 2019-2022 (percent):")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
