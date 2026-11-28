"""Conformal recalibration of quantile forecasts (Phase 3, roadmap 3.4).

The quantile models are overconfident: their quantiles are fitted to the very storms they were
trained on, so on new storms the 80% interval holds only ~74% of outcomes. The fix used here is
split-conformal, applied **one quantile level at a time** so the whole distribution is corrected
(the CRPS and the one-sided 95/99% levels crews care about), not just one interval:

    score_i   = g(y_i) - g(q_tau,i)                   on calibration rows, for each level tau
    shift_tau = the ceil(tau (n + 1))-th smallest score
    q'_tau    = g^-1(g(q_tau) + shift_tau)            then each row's levels are sorted again

``g`` is the scale the shift is applied on: identity (``raw``: every county moves by the same
fraction of customers) or log(y + eps) (``log``: every county moves by the same *factor*, so big
predicted outages widen more than small ones). Under exchangeability of calibration and new rows,
P(y <= q'_tau) >= tau, and < tau + 1/(n + 1) when scores have no ties (Romano et al. 2019 for
the interval version; the one-sided form is the same argument at each level).

**Calibration rows** are out-of-fold predictions on the training years, leave-one-year-out
(``year_folds``), so no validation storm is used to fit the correction and 2023 stays an honest
check of it. Years are the honest unit: storms in one year share a season and a utility
reporting regime, and the shift to correct is the one between years.

``choose_scale`` picks the scale with the lower out-of-fold CRPS by the same leave-one-year-out
scheme applied to the scores (no refitting), again without touching validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage.evaluation.crps import crps_quantiles

SCALES = ("raw", "log")


def _fwd(v, scale: str, eps: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if scale == "raw":
        return v
    if scale == "log":
        return np.log(np.clip(v, 0.0, None) + eps)
    raise ValueError(f"unknown conformal scale {scale!r}; expected one of {SCALES}")


def _inv(z, scale: str, eps: float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    v = z if scale == "raw" else np.exp(z) - eps
    return np.clip(v, 0.0, 1.0)


def year_folds(issue_time: pd.Series, years) -> np.ndarray:
    """Fold label per row = issue year (UTC), clipped into the configured years, so a storm issued
    on Dec 31 just before the first block (e.g. 20190101_01) joins the first year instead of
    forming a fold of its own. One storm has one issue_time, so a storm is never in two folds."""
    y = pd.Series(issue_time).dt.year.to_numpy()
    return np.clip(y, min(years), max(years))


def shifts(y, Q, taus, scale: str, eps: float = 1e-4) -> np.ndarray:
    """Per-level conformal shift (on `scale`) from calibration targets y and quantiles Q (n, k)."""
    y = np.asarray(y, dtype=float)
    Q = np.asarray(Q, dtype=float)
    taus = np.asarray(taus, dtype=float)
    if Q.shape != (len(y), len(taus)):
        raise ValueError(f"Q must be (n_rows, n_taus) = ({len(y)}, {len(taus)}), got {Q.shape}")
    n = len(y)
    if n == 0:
        raise ValueError("no calibration rows")
    s = np.sort(_fwd(y, scale, eps)[:, None] - _fwd(Q, scale, eps), axis=0)
    # ceil(tau (n + 1))-th smallest, 1-based; beyond n the exact rule says +inf -- with the
    # thousands of rows used here that only happens for tau > n / (n + 1), so clamp to the max.
    k = np.minimum(np.ceil(taus * (n + 1)).astype(int), n) - 1
    return s[k, np.arange(len(taus))]


def apply_shifts(Q, c, scale: str, eps: float = 1e-4) -> np.ndarray:
    """Shifted quantiles, back on the fraction scale, clipped to [0, 1] and sorted per row."""
    Z = _fwd(Q, scale, eps) + np.asarray(c, dtype=float)[None, :]
    return np.sort(_inv(Z, scale, eps), axis=1)


def choose_scale(y, Q, taus, folds, scales=SCALES, eps: float = 1e-4) -> tuple[str, pd.DataFrame]:
    """For each candidate scale, the CRPS (and calibration error) of the correction when each
    fold's rows are corrected with shifts fitted on the other folds. Returns the scale with the
    lowest CRPS and the table (with the uncorrected scores as a ``none`` row)."""
    from outage.evaluation.calibration import calibration_error

    y = np.asarray(y, dtype=float)
    Q = np.asarray(Q, dtype=float)
    folds = np.asarray(folds)
    if len(np.unique(folds)) < 2:
        raise ValueError("choose_scale needs at least two folds")
    rows = [
        {
            "scale": "none",
            "crps": float(crps_quantiles(y, Q, taus).mean()),
            "calibration_error": calibration_error(y, Q, taus),
        }
    ]
    for sc in scales:
        Qc = np.empty_like(Q)
        for f in np.unique(folds):
            m = folds == f
            Qc[m] = apply_shifts(Q[m], shifts(y[~m], Q[~m], taus, sc, eps), sc, eps)
        rows.append(
            {
                "scale": sc,
                "crps": float(crps_quantiles(y, Qc, taus).mean()),
                "calibration_error": calibration_error(y, Qc, taus),
            }
        )
    table = pd.DataFrame(rows)
    cand = table[table["scale"] != "none"]
    best = str(cand.loc[cand["crps"].idxmin(), "scale"])
    return best, table.assign(chosen=table["scale"] == best)
