"""LightGBM point forecast of peak_frac (Phase 2). Settings: ``config/models/lgbm_point.yaml``.

For every feature set (full / pre_storm) and target transform (raw / log):

1. fit each grid combination on the training block (2019-2022), early-stopping on the
   validation block (2023) with the training loss (L2 on the transformed target);
2. keep the combination with the lowest validation loss;
3. score it on the original peak_frac scale with the same metrics as the baselines.

Caveat for the report: the validation block is used for early stopping and the grid choice, so
LightGBM's validation scores are slightly optimistic next to the untuned baselines. The
unbiased comparison is the one-time test run on 2024 at the end of Phase 2.

Run ``python -m outage.models.lgbm_point``. Writes the results table, the full grid, gain
importance and every model's validation predictions (``predictions_val.parquet``, the input of
``python -m outage.evaluation.bootstrap``) to ``results/metrics/``, and the chosen boosters to
``models/lgbm_point/`` (git-ignored).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from outage.config import LgbmPointCfg, load_lgbm_point

# lightgbm is imported where it is used, not here: the CNN process (models/cnn.py) imports this
# module, and on macOS LightGBM's and PyTorch's OpenMP libraries in one process segfault.
if TYPE_CHECKING:
    import lightgbm as lgb


# --------------------------------------------------------------------------- target transform
@dataclass(frozen=True)
class Transform:
    """raw: model peak_frac directly. log: model log(peak_frac + eps).
    inverse() always returns a valid fraction in [0, 1]."""

    kind: str
    eps: float = 1e-4

    def forward(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if self.kind == "raw":
            return y
        if self.kind == "log":
            return np.log(y + self.eps)
        raise ValueError(f"unknown transform {self.kind!r}")

    def inverse(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        y = z if self.kind == "raw" else np.exp(z) - self.eps
        return np.clip(y, 0.0, 1.0)


# --------------------------------------------------------------------------- fitting
def grid_points(cfg: LgbmPointCfg) -> list[dict]:
    keys = list(cfg.grid)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*cfg.grid.values())]


def make_model(cfg: LgbmPointCfg, params: dict) -> lgb.LGBMRegressor:
    import lightgbm as lgb

    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=cfg.max_rounds,
        random_state=cfg.seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
        **cfg.fixed,
        **params,
    )


def fit_one(
    X_tr: pd.DataFrame,
    z_tr: np.ndarray,
    X_va: pd.DataFrame,
    z_va: np.ndarray,
    cfg: LgbmPointCfg,
    params: dict,
) -> tuple[lgb.LGBMRegressor, float]:
    """Fit on transformed targets with early stopping on the validation block.
    Returns the model and its best validation loss (L2, transformed scale)."""
    import lightgbm as lgb

    model = make_model(cfg, params)
    model.fit(
        X_tr,
        z_tr,
        eval_X=X_va,  # eval_set is deprecated as of LightGBM 4.7
        eval_y=z_va,
        eval_metric="l2",
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    return model, float(model.best_score_["valid_0"]["l2"])


def predict(model: lgb.LGBMRegressor, X: pd.DataFrame, tf: Transform) -> np.ndarray:
    return tf.inverse(model.predict(X, num_iteration=model.best_iteration_))


# --------------------------------------------------------------------------- experiment
def run(
    panel: pd.DataFrame, cfg: LgbmPointCfg | None = None, verbose: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tune every (feature set, transform) pair on train -> val.

    Returns (best: one row per pair, grid: every fit, models: {(set, transform): model}).
    verbose=True prints one line per fit as it finishes."""
    import time

    from outage.evaluation.metrics import point_metrics
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X

    cfg = cfg or load_lgbm_point()
    split = time_split(panel)
    train, val = panel.iloc[split.train], panel.iloc[split.val]
    y_tr, y_va = train[cfg.target].to_numpy(float), val[cfg.target].to_numpy(float)

    rows, models = [], {}
    n_fits = len(cfg.feature_sets) * len(cfg.transforms) * len(grid_points(cfg))
    for fs_name in cfg.feature_sets:
        fs = feature_set(panel.columns, fs_name)
        X_tr, X_va = make_X(train, fs), make_X(val, fs)
        for kind in cfg.transforms:
            tf = Transform(kind, cfg.log_eps)
            z_tr, z_va = tf.forward(y_tr), tf.forward(y_va)
            best = None
            for params in grid_points(cfg):
                t0 = time.perf_counter()
                model, loss = fit_one(X_tr, z_tr, X_va, z_va, cfg, params)
                if verbose:
                    print(
                        f"[{len(rows) + 1:>2}/{n_fits}] {fs_name:<9} {kind:<3} {params} "
                        f"-> {model.best_iteration_} rounds, val loss {loss:.4g} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
                rows.append(
                    {
                        "feature_set": fs_name,
                        "transform": kind,
                        "n_features": len(fs),
                        **params,
                        "best_iteration": int(model.best_iteration_),
                        "val_loss": loss,
                        **point_metrics(y_va, predict(model, X_va, tf)),
                    }
                )
                if best is None or loss < best[1]:
                    best = (model, loss)
            models[(fs_name, kind)] = best[0]

    grid = pd.DataFrame(rows)
    pick = grid.groupby(["feature_set", "transform"], sort=False)["val_loss"].idxmin()
    best_rows = grid.loc[pick].reset_index(drop=True)
    return best_rows, grid, models


def predictions_val(panel: pd.DataFrame, models: dict, cfg: LgbmPointCfg | None = None):
    """One row per validation storm-county: keys, the true target, and the prediction of every
    chosen LightGBM model and every baseline (columns named like the results table). This is
    the input for the storm bootstrap and the predicted-vs-actual maps. The baselines are fit
    on the same target as the LightGBM models (cfg.target), so the comparison stays like for
    like when the target changes (robustness runs)."""
    from outage.config import load_baselines
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X
    from outage.models.naive import fit_predict

    cfg = cfg or load_lgbm_point()
    val = panel.iloc[time_split(panel).val]
    out = val[["storm_id", "fips", "issue_time", cfg.target]].reset_index(drop=True)
    base_cfg = load_baselines().model_copy(update={"target": cfg.target})
    base_rows, base_preds, _ = fit_predict(panel, cfg=base_cfg)
    if not np.array_equal(base_rows["storm_id"].to_numpy(), out["storm_id"].to_numpy()):
        raise RuntimeError("baseline and LightGBM validation rows are not aligned")
    for name, p in base_preds.items():
        out[name] = p
    for (fs_name, kind), m in models.items():
        X = make_X(val, feature_set(panel.columns, fs_name))
        out[f"lgbm_{fs_name}_{kind}"] = predict(m, X, Transform(kind, cfg.log_eps))
    return out


def importance(models: dict) -> pd.DataFrame:
    """Gain importance of each chosen model, as % of that model's total gain."""
    out = []
    for (fs_name, kind), m in models.items():
        gain = m.booster_.feature_importance("gain", iteration=m.best_iteration_)
        share = 100 * gain / gain.sum() if gain.sum() > 0 else gain
        for f, g in zip(m.booster_.feature_name(), share, strict=True):
            out.append({"feature_set": fs_name, "transform": kind, "feature": f, "gain_pct": g})
    return pd.DataFrame(out).sort_values(
        ["feature_set", "transform", "gain_pct"], ascending=[True, True, False]
    )


def main() -> None:
    from outage import paths
    from outage.config import config_hash, load_features, load_splits

    panel = pd.read_parquet(paths.PANEL)
    cfg = load_lgbm_point()
    best, grid, models = run(panel, cfg, verbose=True)
    h = config_hash(load_splits(), load_features(), cfg)
    for df in (best, grid):
        df["config_hash"] = h

    paths.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    best.to_parquet(paths.METRICS_DIR / "lgbm_point_val.parquet", index=False)
    grid.to_parquet(paths.METRICS_DIR / "lgbm_point_grid_val.parquet", index=False)
    imp = importance(models)
    imp.to_parquet(paths.METRICS_DIR / "lgbm_point_importance.parquet", index=False)
    preds = predictions_val(panel, models, cfg).assign(config_hash=h)
    preds.to_parquet(paths.METRICS_DIR / "predictions_val.parquet", index=False)
    model_dir = paths.MODELS_DIR / "lgbm_point"
    model_dir.mkdir(parents=True, exist_ok=True)
    for (fs_name, kind), m in models.items():
        m.booster_.save_model(
            str(model_dir / f"{fs_name}_{kind}.txt"), num_iteration=m.best_iteration_
        )

    # Side by side with the baselines (errors in percentage points of county customers)
    cols = ["model", "n", "mae", "rmse", "mae_top_decile", "bias"]
    lgbm = best.assign(model="lgbm_" + best["feature_set"] + "_" + best["transform"])
    table = lgbm[cols + ["num_leaves", "min_child_samples", "best_iteration"]].copy()
    base_file = paths.METRICS_DIR / "baselines_val.parquet"
    if base_file.exists():
        table = pd.concat([pd.read_parquet(base_file)[cols], table], ignore_index=True)
    for c in ("mae", "rmse", "mae_top_decile", "bias"):
        table[c] = (100 * table[c]).round(3)
    pd.set_option("display.width", 160)
    print("Validation block 2023 (errors in percentage points of customers):")
    print(table.to_string(index=False))
    print("\nTop 8 features by gain (% of total), per chosen model:")
    top = imp.groupby(["feature_set", "transform"], sort=False).head(8)
    print(top.assign(gain_pct=top["gain_pct"].round(1)).to_string(index=False))


if __name__ == "__main__":
    main()
