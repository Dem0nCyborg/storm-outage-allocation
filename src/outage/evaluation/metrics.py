"""Point-forecast metrics on the original target scale (peak_frac, a fraction of customers).

Models may train on a transformed target (log, etc.), but every number we report is computed on
the original scale, so models and baselines are comparable.

* ``mae``, ``rmse``      -- over all rows of the evaluation block
* ``mae_top_decile``     -- over the rows whose TRUE value is in the top 10% of the block. These
  are the outages that drive crew decisions; a model can look good on MAE by predicting "small"
  everywhere (median peak_frac is 0.5%) and still miss every storm that matters.
* ``bias``               -- mean(pred - true); negative = under-predicts
"""

from __future__ import annotations

import numpy as np

TOP_QUANTILE = 0.9  # "top decile" = true value at or above the block's 90th percentile


def point_metrics(y_true, y_pred, top_quantile: float = TOP_QUANTILE) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1-d and the same length, got {y.shape} {p.shape}"
        )
    if len(y) == 0:
        raise ValueError("no rows to score")
    if np.isnan(y).any() or np.isnan(p).any():
        raise ValueError("NaN in y_true or y_pred: every row must have a prediction")
    err = p - y
    top = y >= np.quantile(y, top_quantile)
    return {
        "n": int(len(y)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "mae_top_decile": float(np.abs(err[top]).mean()),
        "n_top_decile": int(top.sum()),
        "bias": float(err.mean()),
    }
