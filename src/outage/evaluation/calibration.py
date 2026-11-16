"""Calibration of quantile forecasts (Phase 3).

* ``quantile_coverage``: for each level tau, the share of rows with y <= Q_tau. A calibrated
  forecast has share = tau at every level (the reliability diagram's diagonal).
* ``interval_coverage``: for central intervals [Q_(1-l)/2, Q_(1+l)/2], the share of rows inside,
  for each nominal level l whose two ends are among the forecast levels.

With the roadmap's levels (0.05 ... 0.99) the central intervals available are 50%, 80% and 90%;
95% and 99% would need the 2.5% and 0.5% quantiles. The one-sided coverage at 0.95 and 0.99 is
reported instead, which is the side crews care about (how often outages exceed the forecast).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NOMINAL = (0.5, 0.8, 0.9, 0.95, 0.99)


def quantile_coverage(y, Q, taus) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    Q = np.asarray(Q, dtype=float)
    share = (y[:, None] <= Q).mean(axis=0)
    return pd.DataFrame(
        {"tau": list(taus), "share_below": share, "error": share - np.asarray(taus)}
    )


def interval_coverage(y, Q, taus, levels=NOMINAL) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    Q = np.asarray(Q, dtype=float)
    pos = {round(float(t), 6): i for i, t in enumerate(taus)}
    rows = []
    for lvl in levels:
        lo, hi = round((1 - lvl) / 2, 6), round((1 + lvl) / 2, 6)
        if lo not in pos or hi not in pos:
            continue
        inside = (y >= Q[:, pos[lo]]) & (y <= Q[:, pos[hi]])
        width = Q[:, pos[hi]] - Q[:, pos[lo]]
        rows.append(
            {
                "nominal": lvl,
                "coverage": inside.mean(),
                "error": inside.mean() - lvl,
                "median_width": float(np.median(width)),
            }
        )
    return pd.DataFrame(rows)


def calibration_error(y, Q, taus) -> float:
    """Mean absolute gap between nominal and observed one-sided coverage, over all levels."""
    return float(quantile_coverage(y, Q, taus)["error"].abs().mean())


def coverage_indicators(y, Q, taus) -> dict[str, np.ndarray]:
    """Per-row 0/1 indicators whose means are the headline coverages: ``cover_xx`` (inside the
    central xx% interval) and ``below_qxx`` (at or below the xx% quantile, for 0.95 / 0.99)."""
    y = np.asarray(y, dtype=float)
    Q = np.asarray(Q, dtype=float)
    pos = {round(float(t), 6): i for i, t in enumerate(taus)}
    out = {}
    for lvl in NOMINAL:
        lo, hi = round((1 - lvl) / 2, 6), round((1 + lvl) / 2, 6)
        if lo in pos and hi in pos:
            inside = (y >= Q[:, pos[lo]]) & (y <= Q[:, pos[hi]])
            out[f"cover_{int(round(100 * lvl))}"] = inside.astype(float)
    for t in (0.95, 0.99):
        if t in pos:
            out[f"below_q{int(round(100 * t))}"] = (y <= Q[:, pos[t]]).astype(float)
    return out


def coverage_bootstrap(
    storm_ids, y, Q, taus, n_resamples: int = 2000, seed: int = 535, level: float = 0.95
) -> pd.DataFrame:
    """Storm-bootstrap interval for each headline coverage (counties in one storm share an
    outcome, so rows are not independent). A calibrated forecast's interval contains the nominal
    level; one entirely below it ("below nominal") is overconfident beyond sampling noise."""
    from outage.evaluation.bootstrap import resample, storm_groups

    ind = coverage_indicators(y, Q, taus)
    groups = storm_groups(storm_ids)
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_resamples) for k in ind}
    for b in range(n_resamples):
        idx = resample(groups, rng)
        for k, v in ind.items():
            draws[k][b] = v[idx].mean()
    a = (1 - level) / 2
    rows = []
    for k, v in ind.items():
        nominal = int(k.split("_")[1].lstrip("q")) / 100
        lo, hi = np.quantile(draws[k], [a, 1 - a])
        verdict = (
            "below nominal" if hi < nominal else "above nominal" if lo > nominal else "consistent"
        )
        rows.append(
            {"metric": k, "nominal": nominal, "value": float(v.mean()), "lo": float(lo),
             "hi": float(hi), "verdict": verdict}
        )  # fmt: skip
    return pd.DataFrame(rows)


def level_coverage_bootstrap(
    storm_ids, y, Q, taus, n_resamples: int = 2000, seed: int = 535, level: float = 0.95
) -> pd.DataFrame:
    """Share of rows at or below each quantile level, with a storm-bootstrap interval: the data
    of a reliability diagram. One row per level: tau, share_below, lo, hi, gap (= share - tau)."""
    from outage.evaluation.bootstrap import resample, storm_groups

    y = np.asarray(y, dtype=float)
    below = (y[:, None] <= np.asarray(Q, dtype=float)).astype(float)  # (n, k)
    groups = storm_groups(storm_ids)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_resamples, below.shape[1]))
    for b in range(n_resamples):
        draws[b] = below[resample(groups, rng)].mean(axis=0)
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a], axis=0)
    share = below.mean(axis=0)
    return pd.DataFrame(
        {"tau": list(taus), "share_below": share, "lo": lo, "hi": hi,
         "gap": share - np.asarray(taus, dtype=float)}
    )  # fmt: skip
