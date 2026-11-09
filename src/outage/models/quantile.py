"""Quantile LightGBM: a predictive distribution per storm-county (Phase 3, roadmap 3.1).
Settings: ``config/models/lgbm_quantile.yaml``.

For every feature set (full / pre_storm) and target version (raw / log): one LightGBM per
quantile level with the pinball loss, tree size frozen from the Phase 2 point model of the same
set and version, early stopping on 2023 with each model's own loss. Several seeds (the deep
ensemble, step 3) are combined by averaging their quantiles.

**Quantile crossing** (q=0.9 below q=0.75 for some row) is fixed by sorting each row's
quantiles; the share of rows that needed it is reported.

Baseline distribution, ``climatology_dist``: each county's own training storm peaks as an
empirical distribution (the state's when the county has fewer than ``min_storms``). Point
models enter the comparison with CRPS = |error|.

**Conformal recalibration** (``conformal`` in the config; ``evaluation/conformal.py``): each
model is refitted leave-one-training-year-out with the same tree size and, per level, the number
of rounds its early-stopped model used; the out-of-fold quantiles on 2019-2022 give one shift per
level, applied to the 2023 forecast as ``<model>_cp``. 2023 never enters the shift.

Run ``python -m outage.models.quantile``. Writes to results/metrics/:
quantile_val.parquet (scores), quantile_predictions_val.parquet (every quantile of every model),
quantile_calibration_val.parquet (coverage per level), quantile_coverage_ci_val.parquet (storm
bootstrap intervals for the headline coverages), crps_bootstrap_val.parquet,
conformal_shifts_val.parquet and conformal_scale_choice_val.parquet; to models/lgbm_quantile/:
the boosters and oof_train.parquet (out-of-fold training quantiles, for the Phase 4 copula).
"""

from __future__ import annotations

import time
from typing import NamedTuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from outage import paths
from outage.config import LgbmQuantileCfg, load_lgbm_quantile
from outage.evaluation import calibration as cal
from outage.evaluation import conformal as cp
from outage.evaluation.crps import crps_quantiles, crps_sample_groups
from outage.models.lgbm_point import Transform

CP_SUFFIX = "_cp"


class QuantileRun(NamedTuple):
    summary: pd.DataFrame  # one row per distributional forecast
    calibration: pd.DataFrame  # share below each level, per forecast
    predictions: pd.DataFrame  # 2023 rows: every quantile of every forecast
    losses: dict  # name -> per-row CRPS (point models: |error|)
    models: dict  # (feature_set, transform, seed) -> {tau: fitted model}
    shifts: pd.DataFrame  # conformal shift per model / scale / level (empty without conformal)
    scale_choice: pd.DataFrame  # leave-one-year-out CRPS of each conformal scale
    oof: pd.DataFrame  # training rows: out-of-fold quantiles of every model


def model_name(fs_name: str, kind: str) -> str:
    return f"lgbmq_{fs_name}_{kind}"


def col(name: str, tau: float) -> str:
    return f"{name}@{tau:g}"


# --------------------------------------------------------------------------- fitting
def tree_settings() -> pd.DataFrame:
    """num_leaves / min_child_samples chosen for the Phase 2 point models."""
    f = paths.METRICS_DIR / "lgbm_point_val.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `make train` first")
    return pd.read_parquet(f).set_index(["feature_set", "transform"])


def make_model(cfg: LgbmQuantileCfg, params: dict, tau: float, seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=tau,
        n_estimators=cfg.max_rounds,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
        **cfg.fixed,
        **params,
    )


def fit_quantiles(X_tr, z_tr, X_va, z_va, cfg: LgbmQuantileCfg, params: dict, seed: int) -> dict:
    """One early-stopped model per level: {tau: model}."""
    models = {}
    for tau in cfg.quantiles:
        m = make_model(cfg, params, tau, seed)
        m.fit(
            X_tr,
            z_tr,
            eval_X=X_va,
            eval_y=z_va,
            eval_metric="quantile",
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
        )
        models[tau] = m
    return models


def oof_quantiles(X, z, folds, cfg: LgbmQuantileCfg, params: dict, rounds: dict, tf: Transform):
    """Out-of-fold quantiles on the training block: for each fold, one model per level fitted on
    the other folds with the number of rounds in ``rounds[seed][tau]`` (no early stopping, so no
    held-out data is needed), seeds averaged as in the main fit. Returns (n, k), sorted rows."""
    folds = np.asarray(folds)
    out = np.empty((len(z), len(cfg.quantiles)))
    for f in np.unique(folds):
        te = folds == f
        Qs = []
        for seed in cfg.seeds:
            cols = []
            for tau in cfg.quantiles:
                m = make_model(cfg, params, tau, seed)
                m.set_params(n_estimators=max(1, int(rounds[seed][tau])))
                m.fit(X[~te], z[~te])
                cols.append(m.predict(X[te]))
            Qs.append(tf.inverse(np.sort(np.column_stack(cols), axis=1)))
        out[te] = np.sort(np.mean(Qs, axis=0), axis=1)
    return out


def predict_quantiles(models: dict, X, tf: Transform) -> tuple[np.ndarray, float]:
    """(quantiles on the original scale, sorted per row; share of rows that had crossed)."""
    z = np.column_stack([m.predict(X, num_iteration=m.best_iteration_) for m in models.values()])
    crossed = float((np.diff(z, axis=1) < 0).any(axis=1).mean())
    return tf.inverse(np.sort(z, axis=1)), crossed


# --------------------------------------------------------------------------- baseline distribution
def climatology_pools(train: pd.DataFrame, target: str, min_storms: int) -> tuple[dict, dict]:
    """Training peaks per county, and per state for counties with too few storms."""
    county = {f: g.to_numpy(float) for f, g in train.groupby("fips")[target]}
    state = {s: g.to_numpy(float) for s, g in train.groupby("state_fips")[target]}
    return county, state


def climatology_dist(train, ev, target: str, taus, min_storms: int):
    """Per-row CRPS of the empirical climatology distribution, and its quantiles at taus."""
    county, state = climatology_pools(train, target, min_storms)
    overall = train[target].to_numpy(float)
    keys, pools = [], {}
    for f, s in zip(ev["fips"], ev["state_fips"], strict=True):
        if f in county and len(county[f]) >= min_storms:
            k, pool = f"c{f}", county[f]
        elif s in state:
            k, pool = f"s{s}", state[s]
        else:
            k, pool = "all", overall
        keys.append(k)
        pools[k] = pool
    keys = np.asarray(keys)
    crps = crps_sample_groups(ev[target].to_numpy(float), keys, pools)
    qs = {k: np.quantile(p, taus) for k, p in pools.items()}
    Q = np.vstack([qs[k] for k in keys])
    return crps, Q


# --------------------------------------------------------------------------- scoring
def scores(name: str, y, Q, taus, crps, crossed=np.nan, rounds=np.nan) -> tuple[dict, pd.DataFrame]:
    """Summary row and per-level coverage for one distributional forecast."""
    y = np.asarray(y, dtype=float)
    top = y >= np.quantile(y, 0.9)
    qc = cal.quantile_coverage(y, Q, taus).assign(model=name)
    ic = cal.interval_coverage(y, Q, taus).set_index("nominal")["coverage"]
    below = qc.set_index("tau")["share_below"]
    med = Q[:, list(taus).index(0.5)] if 0.5 in taus else np.full(len(y), np.nan)
    row = {
        "model": name,
        "n": len(y),
        "crps": float(np.mean(crps)),
        "crps_top_decile": float(np.mean(crps[top])),
        "mae_median": float(np.abs(med - y).mean()),
        "calibration_error": float(qc["error"].abs().mean()),
        **{f"cover_{int(round(100 * k))}": float(v) for k, v in ic.items()},
        "below_q95": float(below.get(0.95, np.nan)),
        "below_q99": float(below.get(0.99, np.nan)),
        "crossed_rows": crossed,
        "mean_rounds": rounds,
    }
    return row, qc


def run(panel: pd.DataFrame, cfg: LgbmQuantileCfg | None = None, verbose: bool = False):
    """Fit, predict 2023, recalibrate, score. Returns a ``QuantileRun``."""
    from outage.config import load_baselines, load_splits
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X

    cfg = cfg or load_lgbm_quantile()
    taus = list(cfg.quantiles)
    split = time_split(panel)
    train, val = panel.iloc[split.train], panel.iloc[split.val]
    y_tr, y_va = train[cfg.target].to_numpy(float), val[cfg.target].to_numpy(float)
    folds = cp.year_folds(train["issue_time"], load_splits().time_split.train_years)
    settings = tree_settings()
    grid_keys = ["num_leaves", "min_child_samples"]

    preds = val[["storm_id", "fips", "issue_time", cfg.target]].reset_index(drop=True)
    oof = train[["storm_id", "fips", "issue_time", cfg.target]].reset_index(drop=True)
    oof["fold"] = folds
    rows, calib, losses, models = [], [], {}, {}
    shift_rows, choice = [], []

    def add(name, Q, crossed=np.nan, rounds=np.nan):
        crps = crps_quantiles(y_va, Q, taus)
        row, qc = scores(name, y_va, Q, taus, crps, crossed, rounds)
        rows.append(row)
        calib.append(qc)
        losses[name] = crps
        for j, tau in enumerate(taus):
            preds[col(name, tau)] = Q[:, j]
        return row

    for fs_name in cfg.feature_sets:
        fs = feature_set(panel.columns, fs_name)
        X_tr, X_va = make_X(train, fs), make_X(val, fs)
        for kind in cfg.transforms:
            name = model_name(fs_name, kind)
            tf = Transform(kind, cfg.log_eps)
            params = {k: int(settings.loc[(fs_name, kind), k]) for k in grid_keys}
            t0 = time.perf_counter()
            Qs, crossed, rounds, best = [], [], [], {}
            for seed in cfg.seeds:
                ms = fit_quantiles(
                    X_tr, tf.forward(y_tr), X_va, tf.forward(y_va), cfg, params, seed
                )
                Q, c = predict_quantiles(ms, X_va, tf)
                Qs.append(Q)
                crossed.append(c)
                rounds += [m.best_iteration_ for m in ms.values()]
                best[seed] = {tau: m.best_iteration_ for tau, m in ms.items()}
                models[(fs_name, kind, seed)] = ms
            Q = np.sort(np.mean(Qs, axis=0), axis=1)
            row = add(name, Q, float(np.mean(crossed)), float(np.mean(rounds)))
            msg = f"{name:<26} {params}  CRPS {100 * row['crps']:.3f} pp  " + (
                f"80% interval covers {row.get('cover_80', np.nan):.1%}"
            )
            if cfg.conformal is not None:
                Qo = oof_quantiles(X_tr, tf.forward(y_tr), folds, cfg, params, best, tf)
                for j, tau in enumerate(taus):
                    oof[col(name, tau)] = Qo[:, j]
                scale, table = cp.choose_scale(
                    y_tr, Qo, taus, folds, cfg.conformal.scales, cfg.log_eps
                )
                choice.append(table.assign(model=name))
                for sc in cfg.conformal.scales:
                    c = cp.shifts(y_tr, Qo, taus, sc, cfg.log_eps)
                    shift_rows += [
                        {"model": name, "scale": sc, "tau": t, "shift": float(v),
                         "chosen": sc == scale}
                        for t, v in zip(taus, c, strict=True)
                    ]  # fmt: skip
                    if sc == scale:
                        r = add(name + CP_SUFFIX, cp.apply_shifts(Q, c, sc, cfg.log_eps))
                msg += f"  | {name + CP_SUFFIX} ({scale} scale) CRPS {100 * r['crps']:.3f} pp"
                msg += f", 80% covers {r.get('cover_80', np.nan):.1%}"
            if verbose:
                print(f"{msg}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    base = load_baselines()
    crps_c, Q_c = climatology_dist(train, val, cfg.target, taus, base.climatology.min_storms)
    row, qc = scores("climatology_dist", y_va, Q_c, taus, crps_c)
    rows.append(row)
    calib.append(qc)
    losses["climatology_dist"] = crps_c
    for j, tau in enumerate(taus):
        preds[col("climatology_dist", tau)] = Q_c[:, j]

    # point models: CRPS = |error|
    point = pd.read_parquet(paths.METRICS_DIR / "predictions_val.parquet")
    if not np.array_equal(point["storm_id"].to_numpy(), preds["storm_id"].to_numpy()):
        raise RuntimeError("point-model and quantile validation rows are not aligned")
    for c in point.columns:
        if c.startswith(("lgbm_", "climatology_", "persistence")):
            losses[c] = np.abs(point[c].to_numpy(float) - y_va)

    return QuantileRun(
        summary=pd.DataFrame(rows),
        calibration=pd.concat(calib, ignore_index=True),
        predictions=preds,
        losses=losses,
        models=models,
        shifts=pd.DataFrame(shift_rows, columns=["model", "scale", "tau", "shift", "chosen"]),
        scale_choice=(
            pd.concat(choice, ignore_index=True) if choice else pd.DataFrame(columns=["model"])
        ),
        oof=oof,
    )


def main() -> None:
    from outage.config import config_hash, load_evaluation, load_features, load_splits
    from outage.evaluation.bootstrap import bootstrap_losses

    cfg, ecfg = load_lgbm_quantile(), load_evaluation()
    panel = pd.read_parquet(paths.PANEL)
    res = run(panel, cfg, verbose=True)
    summary, calib, preds, losses, models = res[:5]
    taus = list(cfg.quantiles)
    b = ecfg.bootstrap
    comparisons = [p for p in ecfg.crps_comparisons if set(p) <= set(losses)]
    _, diffs = bootstrap_losses(
        preds["storm_id"], preds[cfg.target], losses, comparisons,
        n_resamples=b.n_resamples, seed=b.seed, level=b.level,
    )  # fmt: skip
    ci = pd.concat(
        [
            cal.coverage_bootstrap(
                preds["storm_id"],
                preds[cfg.target],
                preds[[col(name, t) for t in taus]].to_numpy(),
                taus,
                n_resamples=b.n_resamples,
                seed=b.seed,
                level=b.level,
            ).assign(
                model=name
            )  # fmt: skip
            for name in summary["model"]
        ],
        ignore_index=True,
    )
    h = config_hash(load_splits(), load_features(), cfg, ecfg)

    m = paths.METRICS_DIR
    summary.assign(config_hash=h).to_parquet(m / "quantile_val.parquet", index=False)
    calib.assign(config_hash=h).to_parquet(m / "quantile_calibration_val.parquet", index=False)
    preds.assign(config_hash=h).to_parquet(m / "quantile_predictions_val.parquet", index=False)
    diffs.assign(config_hash=h).to_parquet(m / "crps_bootstrap_val.parquet", index=False)
    ci.assign(config_hash=h).to_parquet(m / "quantile_coverage_ci_val.parquet", index=False)
    out = paths.MODELS_DIR / "lgbm_quantile"
    out.mkdir(parents=True, exist_ok=True)
    if cfg.conformal is not None:
        res.shifts.assign(config_hash=h).to_parquet(m / "conformal_shifts_val.parquet", index=False)
        res.scale_choice.assign(config_hash=h).to_parquet(
            m / "conformal_scale_choice_val.parquet", index=False
        )
        res.oof.assign(config_hash=h).to_parquet(out / "oof_train.parquet", index=False)
    for (fs_name, kind, seed), ms in models.items():
        for tau, mod in ms.items():
            mod.booster_.save_model(
                str(out / f"{fs_name}_{kind}_s{seed}_q{tau:g}.txt"),
                num_iteration=mod.best_iteration_,
            )

    pd.set_option("display.width", 200)
    point = pd.DataFrame(
        [{"model": k, "crps": v.mean(), "crps_top_decile": np.nan} for k, v in losses.items()
         if not k.startswith(("lgbmq_", "climatology_dist"))]
    )  # fmt: skip
    show = pd.concat([summary, point], ignore_index=True)
    for c in ("crps", "crps_top_decile", "mae_median"):
        show[c] = (100 * show[c]).round(3)
    for c in [c for c in show.columns if c.startswith(("cover_", "below_", "crossed"))]:
        show[c] = (100 * show[c]).round(1)
    show["calibration_error"] = (100 * show["calibration_error"]).round(2)
    print("\n2023 validation. CRPS in percentage points of customers (point models: CRPS = MAE).")
    print("cover_xx = % of rows inside the central xx% interval; below_q95/q99 = % at or below")
    print("that quantile (ideal 95 / 99); calibration_error = mean |share below - level|, in pp.")
    cols = [
        "model", "crps", "crps_top_decile", "mae_median", "calibration_error", "cover_50",
        "cover_80", "cover_90", "below_q95", "below_q99", "crossed_rows", "mean_rounds",
    ]  # fmt: skip
    print(show[[c for c in cols if c in show.columns]].to_string(index=False))
    d = diffs.copy()
    for c in ("diff", "lo", "hi"):
        d[c] = (100 * d[c]).round(3)
    d["rel_pct"] = d["rel_pct"].round(1)
    print("\nCRPS comparisons (storm bootstrap, 95%; negative = model better):")
    print(
        d[["model", "reference", "metric", "diff", "rel_pct", "lo", "hi", "verdict"]].to_string(
            index=False
        )
    )
    c = ci[ci["model"].isin([n for n in summary["model"] if n.startswith("lgbmq_full")]
                            + ["climatology_dist"])].copy()  # fmt: skip
    for k in ("value", "lo", "hi"):
        c[k] = (100 * c[k]).round(1)
    print("\nCoverage with storm-bootstrap 95% intervals (%, nominal in the metric name):")
    print(
        c.pivot(index="model", columns="metric", values="value").astype(str)
        .add(" [").add(c.pivot(index="model", columns="metric", values="lo").astype(str))
        .add(", ").add(c.pivot(index="model", columns="metric", values="hi").astype(str))
        .add("]").to_string()
    )  # fmt: skip
    if cfg.conformal is not None:
        sc = res.scale_choice.copy()
        for k in ("crps", "calibration_error"):
            sc[k] = (100 * sc[k]).round(3)
        print("\nConformal scale, chosen on the training years (leave-one-year-out; pp):")
        print(sc.pivot(index="model", columns="scale", values="crps").to_string())


if __name__ == "__main__":
    main()
