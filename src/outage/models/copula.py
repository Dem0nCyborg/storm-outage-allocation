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

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats

from outage import paths
from outage.evaluation import conformal as cp

OOF_FILE = paths.MODELS_DIR / "lgbm_quantile" / "oof_train.parquet"
SHIFTS_FILE = paths.METRICS_DIR / "conformal_shifts_val.parquet"
PIT_FILE = "copula_pit_train.parquet"
PARAMS_FILE = "copula_params_train.parquet"
LOYO_FILE = "copula_loyo_train.parquet"
CURVE_FILE = "copula_corr_distance_train.parquet"
TAIL_FILE = "copula_tail_train.parquet"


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


# ---------------------------------------------------------------- normal scores per storm
EARTH_RADIUS_KM = 6371.0


def distance_matrix(lat, lon) -> np.ndarray:
    """Great-circle distance (km) between every pair of points (county centroids)."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    dla, dlo = la[:, None] - la[None, :], lo[:, None] - lo[None, :]
    h = np.sin(dla / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlo / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def score_draws(lo, hi, tails: str, draws: int, clip: float, seed: int) -> np.ndarray:
    """Normal scores of the PITs, (n_rows, n_draws): `draws` uniform draws in [lo, hi]
    (``random``) or one column of midpoints (``mid``)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if tails == "mid":
        return normal_scores(pit(lo, hi, "mid"), clip)[:, None]
    if tails != "random":
        raise ValueError(f"unknown tails rule {tails!r}")
    rng = np.random.default_rng(seed)
    U = lo[:, None] + rng.random((len(lo), draws)) * (hi - lo)[:, None]
    return normal_scores(U, clip)


@dataclass
class Blocks:
    """Normal scores grouped by storm: county positions (into the county order) and scores."""

    storm: list[str]
    year: np.ndarray  # fold (issue year) of each storm
    idx: list[np.ndarray]  # positions of the storm's counties
    Z: list[np.ndarray]  # (n_counties_in_storm, n_draws)

    def subset(self, keep) -> Blocks:
        keep = np.asarray(keep, bool)
        pick = np.flatnonzero(keep)
        return Blocks([self.storm[i] for i in pick], self.year[pick],
                      [self.idx[i] for i in pick], [self.Z[i] for i in pick])  # fmt: skip

    @property
    def n_multi(self) -> int:
        """Storms with at least two counties (the only ones that carry correlation)."""
        return sum(len(i) >= 2 for i in self.idx)


def storm_blocks(df: pd.DataFrame, Z: np.ndarray, fips_order) -> Blocks:
    """Group rows (aligned with the score matrix Z) by storm. Each county once per storm."""
    pos = {f: i for i, f in enumerate(fips_order)}
    missing = sorted(set(df["fips"]) - set(pos))
    if missing:
        raise KeyError(f"counties without a centroid: {missing[:5]}")
    Z = np.asarray(Z, float)
    storms, years, idx, zs = [], [], [], []
    for sid, rows in df.groupby("storm_id", sort=True).indices.items():
        ii = np.array([pos[f] for f in df["fips"].to_numpy()[rows]])
        if len(np.unique(ii)) != len(ii):
            raise ValueError(f"storm {sid} lists a county twice")
        storms.append(sid)
        years.append(df["fold"].to_numpy()[rows[0]])
        idx.append(ii)
        zs.append(Z[rows])
    return Blocks(storms, np.asarray(years), idx, zs)


# ---------------------------------------------------------------- correlation structures
SIZE_BINS = (2, 6, 11, 21, 51, 10_000)  # storms by number of counties: 2-5, 6-10, ..., 51+


def size_labels() -> list[str]:
    e = SIZE_BINS
    return [f"{a}-{b - 1}" if b < 10_000 else f"{a}+" for a, b in zip(e, e[1:], strict=False)]


@dataclass
class Corr:
    """Correlation over all counties (order of the fit), plus an optional storm-wide floor that
    grows with the storm's number of counties n: size_max * n / (n + size_half), added to every
    off-diagonal entry of that storm's matrix. ``sub`` gives a storm's matrix."""

    R: np.ndarray
    size_max: float = 0.0
    size_half: float = 1.0

    def sub(self, ii) -> np.ndarray:
        ii = np.asarray(ii)
        S = self.R[np.ix_(ii, ii)]
        if self.size_max > 0:
            n = len(ii)
            S = S + self.size_max * n / (n + self.size_half) * (1.0 - np.eye(n))
        return S


def as_corr(R) -> Corr:
    return R if isinstance(R, Corr) else Corr(np.asarray(R, float))


def structured(D: np.ndarray, kind: str, params: dict) -> Corr:
    """A structured model as a ``Corr``. ``exp_decay_size_floor``:
    R_ij = size_max * n / (n + size_half) + sill * exp(-d_ij / length_km) in a storm of n
    counties (sill + size_max < 1, so every storm's matrix is positive definite)."""
    if kind == "exp_decay_size_floor":
        R = params["sill"] * np.exp(-D / params["length_km"])
        np.fill_diagonal(R, 1.0)
        return Corr(R, params["size_max"], params["size_half"])
    return Corr(structured_corr(D, kind, params))


def structured_corr(D: np.ndarray, kind: str, params: dict) -> np.ndarray:
    """Correlation matrix of a structured model over all counties (distances D, km):
    exchangeable   R_ij = rho
    exp_decay      R_ij = sill * exp(-d_ij / length_km)
    exp_decay_floor R_ij = floor + sill * exp(-d_ij / length_km)     (sill + floor <= 1)
    Each is positive definite: a mix of the identity, a constant matrix and the exponential
    kernel, which is positive definite for great-circle distances (Gneiting 2013)."""
    n = len(D)
    if kind == "independent":
        R = np.zeros((n, n))
    elif kind == "exchangeable":
        R = np.full((n, n), params["rho"])
    elif kind == "exp_decay":
        R = params["sill"] * np.exp(-D / params["length_km"])
    elif kind == "exp_decay_floor":
        R = params["floor"] + params["sill"] * np.exp(-D / params["length_km"])
    else:
        raise ValueError(f"not a structured correlation model: {kind!r}")
    np.fill_diagonal(R, 1.0)
    return R


def _unpack(kind: str, theta) -> dict:
    """Unconstrained optimizer parameters -> model parameters."""
    th = np.asarray(theta, float)
    if kind == "exchangeable":
        return {"rho": float(special.expit(th[0]))}
    if kind == "exp_decay":
        return {"sill": float(special.expit(th[0])), "length_km": float(np.exp(th[1]))}
    if kind == "exp_decay_floor":
        w = special.softmax([th[0], th[1], 0.0])  # sill, floor, rest: sill + floor < 1
        return {"sill": float(w[0]), "floor": float(w[1]), "length_km": float(np.exp(th[2]))}
    if kind == "exp_decay_size_floor":
        w = special.softmax([th[0], th[1], 0.0])  # sill, size_max, rest: sill + size_max < 1
        return {"sill": float(w[0]), "size_max": float(w[1]), "length_km": float(np.exp(th[2])),
                "size_half": float(np.exp(th[3]))}  # fmt: skip
    raise ValueError(f"nothing to fit for {kind!r}")


def _starts(kind: str) -> list[np.ndarray]:
    if kind == "exchangeable":
        return [np.array([-2.0])]
    if kind == "exp_decay":
        return [np.array([0.0, np.log(L)]) for L in (100.0, 300.0)]
    if kind == "exp_decay_size_floor":
        return [np.array([0.0, -1.0, np.log(L), np.log(50.0)]) for L in (100.0, 300.0)]
    return [np.array([0.0, -1.0, np.log(L)]) for L in (100.0, 300.0)]


def loglik(blocks: Blocks, R) -> float:
    """Gaussian log-likelihood of the storms' normal scores under correlation R (a matrix or a
    ``Corr``), MINUS the log-likelihood under independence, averaged over draws and summed over
    storms. 0 for R = I; positive = R explains how counties move together better."""
    C = as_corr(R)
    total = 0.0
    for ii, Z in zip(blocks.idx, blocks.Z, strict=True):
        if len(ii) < 2:
            continue
        try:
            c = linalg.cho_factor(C.sub(ii), lower=True, check_finite=False)
        except linalg.LinAlgError:
            return -np.inf
        logdet = 2 * np.log(np.diag(c[0])).sum()
        quad = np.einsum("ij,ij->j", Z, linalg.cho_solve(c, Z, check_finite=False))
        total += -0.5 * (logdet + quad - np.einsum("ij,ij->j", Z, Z)).mean()
    return float(total)


def fit_structured(blocks: Blocks, D: np.ndarray, kind: str) -> tuple[dict, float]:
    """Maximum-likelihood parameters of a structured model (exact Gaussian likelihood of each
    storm's scores; several starting points, best kept). Returns (params, log-lik gain)."""
    if kind == "independent":
        return {}, 0.0

    def neg(th):
        v = loglik(blocks, structured(D, kind, _unpack(kind, th)))
        return 1e12 if not np.isfinite(v) else -v

    best = None
    for th0 in _starts(kind):
        r = optimize.minimize(neg, th0, method="L-BFGS-B", options={"maxiter": 200})
        if best is None or r.fun < best.fun:
            best = r
    return _unpack(kind, best.x), float(-best.fun)


def pairwise_corr(blocks: Blocks, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pair-by-pair correlation of the normal scores over the storms both counties are in
    (uncentred: the scores are standard normal by construction), and the number of shared
    storms. Pairs that never meet get r = 0 and n = 0."""
    S, Q, N = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for ii, Z in zip(blocks.idx, blocks.Z, strict=True):
        ix = np.ix_(ii, ii)
        S[ix] += Z @ Z.T / Z.shape[1]
        Q[ix] += (Z**2).mean(axis=1)[:, None]  # z_i^2 summed over storms shared with j
        N[ix] += 1
    den = np.sqrt(Q * Q.T)
    r = np.divide(S, den, out=np.zeros((n, n)), where=den > 0)
    np.fill_diagonal(r, 1.0)
    return np.clip(r, -1.0, 1.0), N


def nearest_correlation(A: np.ndarray, min_eig: float, tol: float = 1e-10,
                        max_iter: int = 1000) -> np.ndarray:  # fmt: skip
    """Nearest correlation matrix (Higham 2002, alternating projections with Dykstra's
    correction), then eigenvalues floored at `min_eig` and the diagonal rescaled to 1, so every
    sub-matrix has a Cholesky factor. A matrix that already qualifies is returned unchanged."""
    A = (np.asarray(A, float) + np.asarray(A, float).T) / 2
    if np.linalg.eigvalsh(A)[0] >= min_eig and np.allclose(np.diag(A), 1.0):
        return A
    Y, dS = A.copy(), np.zeros_like(A)
    for _ in range(max_iter):
        Rk = Y - dS
        w, V = np.linalg.eigh(Rk)
        X = (V * np.maximum(w, 0.0)) @ V.T
        dS = X - Rk
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        done = np.linalg.norm(Y_new - Y) < tol * max(1.0, np.linalg.norm(Y))
        Y = Y_new
        if done:
            break
    w, V = np.linalg.eigh((Y + Y.T) / 2)
    Y = (V * np.maximum(w, min_eig)) @ V.T
    d = np.sqrt(np.diag(Y))
    Y = Y / d[:, None] / d[None, :]
    return (Y + Y.T) / 2


def blend_corr(R_struct, r, N, kappa: float, min_eig: float) -> np.ndarray:
    """Pair-by-pair estimate shrunk toward the structured model, more for pairs with fewer
    shared storms: R_ij = S_ij + n_ij / (n_ij + kappa) * (r_ij - S_ij); then the nearest
    correlation matrix. kappa = inf gives the structured model."""
    if np.isinf(kappa):
        return nearest_correlation(R_struct, min_eig)
    w = N / (N + kappa)
    B = R_struct + w * (r - R_struct)
    np.fill_diagonal(B, 1.0)
    return nearest_correlation(B, min_eig)


def loyo_scores(blocks: Blocks, D: np.ndarray, structures, blend_base: str, kappas,
                min_eig: float) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Leave-one-training-year-out log-likelihood gain (over independence) of every structure,
    and of the blend for each kappa. Fits never see the held-out year."""
    rows, krows = [], []
    for f in np.unique(blocks.year):
        tr, te = blocks.subset(blocks.year != f), blocks.subset(blocks.year == f)
        fitted = {}
        for kind in structures:
            if kind == "blend":
                continue
            params, _ = fit_structured(tr, D, kind)
            fitted[kind] = structured(D, kind, params)
            rows.append({"fold": str(f), "structure": kind, "loglik": loglik(te, fitted[kind]),
                         "n_storms": te.n_multi})  # fmt: skip
        if "blend" in structures:
            if blend_base not in fitted:
                params, _ = fit_structured(tr, D, blend_base)
                fitted[blend_base] = structured(D, blend_base, params)
            r, N = pairwise_corr(tr, len(D))
            for k in [*kappas, np.inf]:
                R = blend_corr(fitted[blend_base].R, r, N, k, min_eig)
                krows.append({"fold": str(f), "kappa": float(k), "loglik": loglik(te, R),
                              "n_storms": te.n_multi})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(krows)


@dataclass
class CopulaFit:
    """Fitted correlation matrices over all counties (order `fips`) and the parameter table."""

    fips: list[str]
    R: dict[str, Corr]
    params: pd.DataFrame
    loyo: pd.DataFrame
    kappa: pd.DataFrame


def fit_copula(blocks: Blocks, D: np.ndarray, fips, cfg, with_loyo: bool = True) -> CopulaFit:
    """Fit every configured structure on all of `blocks`. kappa of the blend is the one with the
    best leave-one-year-out log-likelihood (training years only)."""
    fc = cfg.fit
    kinds = [k for k in cfg.structures if k != "blend"]
    if "blend" in cfg.structures and fc.blend_base not in kinds:
        kinds.append(fc.blend_base)
    R, rows = {}, []
    for kind in kinds:
        params, ll = fit_structured(blocks, D, kind)
        R[kind] = structured(D, kind, params)
        rows.append({"structure": kind, **params, "n_params": len(params), "loglik": ll})
    loyo = kappa = pd.DataFrame()
    if with_loyo:
        loyo, kappa = loyo_scores(blocks, D, cfg.structures, fc.blend_base, fc.kappa_grid,
                                  fc.min_eig)  # fmt: skip
    if "blend" in cfg.structures:
        if kappa.empty:
            raise ValueError("the blend's kappa is chosen leave-one-year-out: with_loyo=True")
        tot = kappa.groupby("kappa")["loglik"].sum()
        k = float(tot.idxmax())
        r, N = pairwise_corr(blocks, len(D))
        R["blend"] = Corr(blend_corr(R[fc.blend_base].R, r, N, k, fc.min_eig))
        base = next(x for x in rows if x["structure"] == fc.blend_base)
        shared = {c: base[c] for c in ("sill", "floor", "length_km") if c in base}
        rows.append(
            {"structure": "blend", **shared, "kappa": k, "n_params": base["n_params"] + 1,
             "loglik": loglik(blocks, R["blend"])}
        )  # fmt: skip
    params = pd.DataFrame(rows)
    params["loglik_per_storm"] = params["loglik"] / blocks.n_multi
    if not loyo.empty:
        lo = loyo.groupby("structure")["loglik"].sum() / loyo.groupby("structure")["n_storms"].sum()
        params["loyo_loglik_per_storm"] = params["structure"].map(lo)
        if "blend" in cfg.structures:
            kk = kappa[kappa["kappa"] == params.loc[params.structure == "blend", "kappa"].item()]
            params.loc[params.structure == "blend", "loyo_loglik_per_storm"] = (
                kk["loglik"].sum() / kk["n_storms"].sum()
            )
    params = params[params["structure"].isin(cfg.structures)].reset_index(drop=True)
    R = {k: v for k, v in R.items() if k in cfg.structures}
    R["independent"] = Corr(np.eye(len(D)))
    return CopulaFit(list(fips), R, params, loyo, kappa)


def corr_by_distance(blocks: Blocks, D: np.ndarray, edges) -> pd.DataFrame:
    """Pooled correlation of the normal scores of county pairs in the same storm, by distance
    bin (the empirical curve the decay models are fitted to)."""
    edges = np.asarray(edges, float)
    k = len(edges) - 1
    S, Qa, Qb, P, M = (np.zeros(k) for _ in range(5))
    for ii, Z in zip(blocks.idx, blocks.Z, strict=True):
        if len(ii) < 2:
            continue
        a, b = np.triu_indices(len(ii), 1)
        d = D[ii[a], ii[b]]
        j = np.digitize(d, edges) - 1
        ok = (j >= 0) & (j < k)
        prod = (Z[a] * Z[b]).mean(axis=1)
        np.add.at(S, j[ok], prod[ok])
        np.add.at(Qa, j[ok], (Z[a] ** 2).mean(axis=1)[ok])
        np.add.at(Qb, j[ok], (Z[b] ** 2).mean(axis=1)[ok])
        np.add.at(P, j[ok], 1)
        np.add.at(M, j[ok], d[ok])
    return pd.DataFrame({"d_lo_km": edges[:-1], "d_hi_km": edges[1:], "n_pairs": P.astype(int),
                         "mean_d_km": np.divide(M, P, out=np.full(k, np.nan), where=P > 0),
                         "corr": np.divide(S, np.sqrt(Qa * Qb), out=np.full(k, np.nan),
                                           where=P > 0)})  # fmt: skip


def pair_tail_prob(rho, level: float) -> np.ndarray:
    """P(Z_i > z and Z_j > z), z = Phi^-1(level), for a standard bivariate normal with
    correlation rho (interpolated on a fine grid of rho)."""
    key = round(float(level), 12)
    if key not in _TAIL_GRID:
        z = stats.norm.ppf(level)
        grid = np.linspace(-0.99, 0.999, 400)
        vals = [stats.multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([-z, -z]) for r in grid]
        _TAIL_GRID[key] = (grid, np.array(vals))
    grid, vals = _TAIL_GRID[key]
    return np.interp(np.asarray(rho, float), grid, vals)


_TAIL_GRID: dict = {}


def tail_check(pits: pd.DataFrame, fips_order, R: dict, level: float) -> pd.DataFrame:
    """Training-side tail check. For county pairs in the same storm: the share with both
    outcomes above their forecast's `level` quantile (PIT interval entirely above `level`), and
    the share each structure's Gaussian copula implies, by storm size and overall."""
    pos = {f: i for i, f in enumerate(fips_order)}
    above = (pits["lo"] >= level).to_numpy()
    f_all = pits["fips"].to_numpy()
    edges = np.asarray(SIZE_BINS)
    labels = size_labels()
    n_bins = len(labels)
    obs, cnt = np.zeros(n_bins), np.zeros(n_bins)
    pred = {k: np.zeros(n_bins) for k in R}
    for _, rows in pits.groupby("storm_id", sort=True).indices.items():
        n = len(rows)
        if n < 2:
            continue
        b = np.digitize(n, edges) - 1
        ii = np.array([pos[f] for f in f_all[rows]])
        a, c = np.triu_indices(n, 1)
        obs[b] += (above[rows][a] & above[rows][c]).sum()
        cnt[b] += len(a)
        for k, C in R.items():
            pred[k][b] += pair_tail_prob(as_corr(C).sub(ii)[a, c], level).sum()

    def rate(x):
        per_bin = np.divide(x, cnt, out=np.full(n_bins, np.nan), where=cnt > 0)
        return [*per_bin, x.sum() / max(cnt.sum(), 1)]

    out = pd.DataFrame({"storms_size": [*labels, "all"], "n_pairs": [*cnt, cnt.sum()],
                        "observed": rate(obs)})  # fmt: skip
    for k in R:
        out[k] = rate(pred[k])
    return out


# ---------------------------------------------------------------- scenarios
def quantile_values(Q: np.ndarray, taus, U: np.ndarray) -> np.ndarray:
    """Each county's forecast quantile function at its own percentiles: Q (n, k) quantiles of n
    counties, U (m, n) percentiles -> (m, n). Piecewise linear between the levels and flat
    beyond the outer ones, exactly as in ``evaluation/crps.py``."""
    Q = np.sort(np.asarray(Q, float), axis=1)
    U = np.asarray(U, float)
    taus = np.asarray(taus, float)
    if U.ndim != 2 or U.shape[1] != Q.shape[0]:
        raise ValueError(f"U must be (n_scenarios, {Q.shape[0]}), got {U.shape}")
    return np.column_stack([np.interp(U[:, i], taus, Q[i]) for i in range(Q.shape[0])])


def normal_draws(storm_id: str, n_counties: int, n_scenarios: int, seed: int) -> np.ndarray:
    """Independent standard normal draws (n_scenarios, n_counties) for one storm, seeded by the
    storm id: the same storm always gets the same draws, whatever else is sampled, and every
    correlation structure is fed the SAME draws (common random numbers), so structures differ
    only by their matrix, not by Monte Carlo luck."""
    rng = np.random.default_rng([seed, zlib.crc32(str(storm_id).encode())])
    return rng.standard_normal((n_scenarios, n_counties))


def sample_storm(Q: np.ndarray, taus, R: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Scenarios for one storm: correlated normals E L^T (R = L L^T, the storm's counties'
    correlation), mapped to percentiles and through each county's quantile function. (m, n)."""
    Z = np.asarray(E, float) @ np.linalg.cholesky(np.asarray(R, float)).T
    return quantile_values(Q, taus, stats.norm.cdf(Z))


def storm_scenarios(df: pd.DataFrame, qcols_: list[str], taus, R, fips_order,
                    n_scenarios: int, seed: int):  # fmt: skip
    """Yield (storm_id, row positions in df, scenarios (m, n)) for every storm in df, with the
    storm's rows in FIPS order. R: correlation over all counties (order fips_order), a matrix
    or a ``Corr``."""
    C = as_corr(R)
    pos = {f: i for i, f in enumerate(fips_order)}
    fips, Qall = df["fips"].to_numpy(), df[qcols_].to_numpy(float)
    for sid, rows in df.groupby("storm_id", sort=True).indices.items():
        rows = rows[np.argsort(fips[rows], kind="stable")]
        ii = np.array([pos[f] for f in fips[rows]])
        E = normal_draws(sid, len(rows), n_scenarios, seed)
        yield sid, rows, sample_storm(Qall[rows], taus, C.sub(ii), E)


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


def check_hash_as(df: pd.DataFrame, expected: str, what: str) -> None:
    """Refuse a Phase 4 results file written under another copula config."""
    got = set(df["config_hash"])
    if got != {expected}:
        raise RuntimeError(f"{what} has config hash {sorted(got)}, current is {expected}: "
                           "rerun `make copula`")  # fmt: skip


def county_distances() -> tuple[list[str], np.ndarray]:
    """Study counties in FIPS order and their centroid distances (km)."""
    ref = pd.read_parquet(paths.COUNTY_REF).sort_values("fips").reset_index(drop=True)
    return ref["fips"].tolist(), distance_matrix(ref["lat"], ref["lon"])


def save_fit(fit: CopulaFit, path, config_hash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"R_{k}": c.R for k, c in fit.R.items()}
    arrays |= {f"S_{k}": np.array([c.size_max, c.size_half]) for k, c in fit.R.items()}
    np.savez_compressed(path, fips=np.array(fit.fips), config_hash=np.array(config_hash), **arrays)


def load_fit(path, config_hash: str | None = None) -> tuple[list[str], dict[str, Corr]]:
    """Fitted matrices; with `config_hash`, refuses a fit made under another config."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `make copula` first")
    with np.load(path) as f:
        got = str(f["config_hash"])
        if config_hash is not None and got != config_hash:
            raise RuntimeError(f"{path.name} was fitted under config {got}, current is "
                               f"{config_hash}: rerun `make copula`")  # fmt: skip
        out = {}
        for k in f.files:
            if k.startswith("R_"):
                size_max, size_half = f[f"S_{k[2:]}"]
                out[k[2:]] = Corr(f[k], float(size_max), float(size_half))
        return f["fips"].tolist(), out


def fit_dir():
    return paths.MODELS_DIR / "copula"


def main() -> None:
    import time

    from outage.config import config_hash, load_copula, load_lgbm_quantile

    cfg, qcfg = load_copula(), load_lgbm_quantile()
    pc = cfg.pit
    oof, shifts = pd.read_parquet(OOF_FILE), pd.read_parquet(SHIFTS_FILE)
    check_hash(oof, OOF_FILE.name)
    check_hash(shifts, SHIFTS_FILE.name)
    h = config_hash(cfg, qcfg)
    m = paths.METRICS_DIR
    pd.set_option("display.width", 160)

    # step 1: percentiles of the training outcomes
    pits = training_pits(oof, shifts, cfg, qcfg)
    check = pit_check(pits, qcfg.quantiles)
    check.assign(config_hash=h).to_parquet(m / PIT_FILE, index=False)
    show = check.copy()
    for c in show.columns:
        if c.startswith(("below_", "flat_")) or c == "mean_abs_gap":
            show[c] = (100 * show[c]).round(1)
    print(f"Corrected out-of-fold forecasts of {cfg.marginal}, 2019-2022 (percent):")
    print(show.to_string(index=False))

    # step 2: correlation structures, for the configured tails rule and the other one
    fips, D = county_distances()
    params, loyo, curves = [], [], []
    for tails in (pc.tails, "mid" if pc.tails == "random" else "random"):
        t0 = time.perf_counter()
        Z = score_draws(pits["lo"], pits["hi"], tails, pc.draws, pc.clip, pc.seed)
        blocks = storm_blocks(pits, Z, fips)
        fit = fit_copula(blocks, D, fips, cfg)
        save_fit(fit, fit_dir() / f"fit_train_{tails}.npz", h)
        params.append(fit.params.assign(tails=tails))
        loyo.append(pd.concat([fit.loyo.assign(kappa=np.nan), fit.kappa.assign(structure="blend")],
                              ignore_index=True).assign(tails=tails))  # fmt: skip
        curves.append(corr_by_distance(blocks, D, cfg.fit.distance_bins_km).assign(tails=tails))
        if tails == pc.tails:
            tail = tail_check(pits, fips, fit.R, cfg.selection.tail_level)
        print(f"\nfitted with tails={tails} ({time.perf_counter() - t0:.0f}s)")
    params = pd.concat(params, ignore_index=True)
    params.assign(config_hash=h).to_parquet(m / PARAMS_FILE, index=False)
    pd.concat(loyo, ignore_index=True).assign(config_hash=h).to_parquet(m / LOYO_FILE, index=False)
    curves = pd.concat(curves, ignore_index=True)
    curves.assign(config_hash=h).to_parquet(m / CURVE_FILE, index=False)
    tail.assign(config_hash=h).to_parquet(m / TAIL_FILE, index=False)

    shown = ("tails", "structure", "rho", "sill", "floor", "size_max", "size_half", "length_km",
             "kappa", "n_params", "loglik_per_storm", "loyo_loglik_per_storm")  # fmt: skip
    cols = [c for c in shown if c in params]
    print("\nCorrelation structures, 2019-2022 (log-likelihood gain over independence per storm):")
    print(params[cols].round(3).to_string(index=False))
    print("\nCorrelation of normal scores by distance (pairs in the same storm):")
    print(curves.pivot(index=["d_lo_km", "d_hi_km"], columns="tails", values="corr")
          .round(3).to_string())  # fmt: skip
    lvl = f"{cfg.selection.tail_level:.0%}"
    print(f"\nBoth counties of a pair above their own {lvl} quantile, observed vs each fitted "
          f"copula (tails={pc.tails}), by storm size (counties):")  # fmt: skip
    print(tail.round(4).to_string(index=False))
    L = params.set_index(["tails", "structure"])["length_km"].dropna()
    for kind in sorted({k for _, k in L.index}):
        a, b = L.get((pc.tails, kind)), L.get(("mid" if pc.tails == "random" else "random", kind))
        if a is not None and b is not None:
            flag = "  <-- more than 10% apart" if abs(b - a) / a > 0.10 else ""
            print(f"decay length {kind}: {a:.0f} km ({pc.tails}) vs {b:.0f} km{flag}")


if __name__ == "__main__":
    main()
