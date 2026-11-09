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
