"""The one-time 2024 test of the Phase 3 forecasts. Run it ONCE, after Phase 3 is settled.

Same protocol as the Phase 2 test (``final_test.py``); nothing here is chosen on 2024:

1. Out-of-range check, features only: every tabular ``full`` feature and every weather-patch
   channel (centre cell), share of 2024 rows outside the 2019-2023 1st-99th percentile range.
   A feature far outside stops the run.
2. Every model is refitted on 2019-2023 with what 2023 chose, frozen in results files whose
   config hash must match the current config:
   * quantile LightGBM ``lgbmq_full_log``: tree size from the Phase 2 point model, and per seed
     and level the boosting rounds early stopping found (``quantile_rounds_val.parquet``);
   * ``cnn_full_log`` and ``mlp_full_log``: per seed, the epochs early stopping found
     (``models/cnn/epochs.parquet``).
   Each is a 5-seed quantile average (``_qavg``). The conformal correction (``_cp``) is refitted
   the same way as before, now leave-one-year-out over 2019-2023, on the scale chosen then.
3. ``climatology_dist`` is refitted on 2019-2023. Point models come from the Phase 2 test
   (``predictions_test.parquet``), with CRPS = |error|.
4. Everything is scored on 2024. The comparisons in ``evaluation.yaml: final_dist_comparisons``
   are bootstrapped over the 240 test storms and, for the same pairs, over the 2023 storms, so
   each verdict sits next to its validation counterpart.

LightGBM and PyTorch never share a process (their OpenMP libraries crash together on macOS):
each model family is fitted in its own subprocess (``--part lgbm`` / ``--part cnn``, writing to
models/final_dist/), and this process only scores.

Refuses to overwrite existing results unless --rerun is given.

Run: ``python -m outage.evaluation.final_test_dist`` (``make final-dist``, ~15 min). Writes to
results/metrics/: dist_test.parquet (scores), quantile_predictions_test.parquet (every quantile,
float32), dist_calibration_test.parquet, dist_coverage_ci_test.parquet,
dist_bootstrap_test.parquet, dist_final_test_summary.parquet (2023 vs 2024 verdicts),
dist_conformal_shifts_test.parquet, range_check_dist_test.parquet, calibration_curve_test.parquet;
and results/figures/calibration_test.png.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd

from outage import paths

RESULT = "dist_final_test_summary.parquet"
PARTS = ("lgbm", "cnn")
LGBM = ("full", "log")  # the quantile LightGBM carried forward (feature set, transform)
QAVG, CP = "_qavg", "_cp"
FIGURE_MODELS = ["lgbmq_full_log_qavg_cp", "cnn_full_log_qavg_cp", "climatology_dist"]


def part_dir():
    return paths.MODELS_DIR / "final_dist"


def keys(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return df[["storm_id", "fips", "issue_time", target]].reset_index(drop=True)


def quantile_frame(base: pd.DataFrame, forecasts: dict, taus) -> pd.DataFrame:
    from outage.models.quantile import col

    cols = {col(n, t): Q[:, j] for n, Q in forecasts.items() for j, t in enumerate(taus)}
    return pd.concat([base, pd.DataFrame(cols)], axis=1)


def corrected(name, Q, Qo, y_tr, taus, scale, eps) -> tuple[dict, list[dict]]:
    """{name: Q, name_cp: Q shifted with shifts fitted on the out-of-fold Qo} and the shifts."""
    from outage.evaluation import conformal as cp

    c = cp.shifts(y_tr, Qo, taus, scale, eps)
    rows = [{"model": name, "scale": scale, "tau": t, "shift": float(v)}
            for t, v in zip(taus, c, strict=True)]  # fmt: skip
    return {name: Q, name + CP: cp.apply_shifts(Q, c, scale, eps)}, rows


# --------------------------------------------------------------------------- frozen settings
def _check_hash(df: pd.DataFrame, now: str, what: str, redo: str) -> None:
    got = set(df["config_hash"])
    if got != {now}:
        raise RuntimeError(f"{what} was made with config {got}, current config is {now}: "
                           f"rerun `{redo}` first (it is deterministic)")  # fmt: skip


def frozen_lgbm() -> tuple[dict, str]:
    """{seed: {tau: rounds}} for the carried-forward quantile model, and its conformal scale."""
    from outage.config import (
        config_hash,
        load_evaluation,
        load_features,
        load_lgbm_quantile,
        load_splits,
    )

    m = paths.METRICS_DIR
    qcfg = load_lgbm_quantile()
    now = config_hash(load_splits(), load_features(), qcfg, load_evaluation())
    files = ("quantile_val.parquet", "quantile_rounds_val.parquet", "conformal_shifts_val.parquet")
    for f in files:
        if not (m / f).exists():
            raise FileNotFoundError(f"{m / f} not found: run `make quantile` first")
    for f in files:
        _check_hash(pd.read_parquet(m / f), now, f, "make quantile")
    r = pd.read_parquet(m / "quantile_rounds_val.parquet")
    r = r[(r["feature_set"] == LGBM[0]) & (r["transform"] == LGBM[1])]
    rounds = {int(s): dict(zip(g["tau"], g["rounds"].astype(int), strict=True))
              for s, g in r.groupby("seed")}  # fmt: skip
    if sorted(rounds) != sorted(qcfg.seeds):
        raise RuntimeError(f"rounds saved for seeds {sorted(rounds)}, config has {qcfg.seeds}")
    sh = pd.read_parquet(m / "conformal_shifts_val.parquet")
    name = f"lgbmq_{LGBM[0]}_{LGBM[1]}{QAVG}"
    scale = sh[(sh["model"] == name) & sh["chosen"]]["scale"].unique()
    if len(scale) != 1:
        raise RuntimeError(f"no single conformal scale chosen for {name}: {scale}")
    return rounds, str(scale[0])


def frozen_cnn() -> tuple[dict, dict]:
    """{(model, seed): epochs} and {model_qavg: conformal scale} from the 2023 CNN run."""
    from outage.config import config_hash, load_cnn, load_evaluation, load_grids, load_lgbm_quantile

    now = config_hash(load_cnn(), load_grids(), load_lgbm_quantile(), load_evaluation())
    files = [paths.METRICS_DIR / "cnn_val.parquet",
             paths.METRICS_DIR / "cnn_conformal_shifts_val.parquet",
             paths.MODELS_DIR / "cnn" / "epochs.parquet"]  # fmt: skip
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: run `make cnn` first")
    for f in files:
        _check_hash(pd.read_parquet(f), now, f.name, "make cnn")
    ep = pd.read_parquet(files[2])
    epochs = {(r.model, int(r.seed)): int(r.epochs) for r in ep.itertuples()}
    sh = pd.read_parquet(files[1])
    scales = sh.groupby("model")["scale"].first().to_dict()
    return epochs, scales


# --------------------------------------------------------------------------- 1. range check
def range_checks(panel: pd.DataFrame, grids: dict, split) -> pd.DataFrame:
    from outage.evaluation.final_test import range_check
    from outage.features.tabular import feature_set

    tab = range_check(panel, feature_set(panel.columns, "full").columns, split.train, split.test)
    c = grids["X"].shape[-1] // 2
    centre = pd.DataFrame(grids["X"][:, :, c, c], columns=[f"grid_{n}" for n in grids["channels"]])
    grid = range_check(centre, list(centre.columns), split.train, split.test)
    return pd.concat([tab, grid], ignore_index=True).sort_values("excess_pp", ascending=False)


# --------------------------------------------------------------------------- 2. refits
def lgbm_part(panel: pd.DataFrame, rounds: dict, scale: str, qcfg=None) -> tuple:
    """Quantile LightGBM on 2019-2023 -> 2024 quantiles of ``_qavg`` and ``_qavg_cp``."""
    from outage.config import load_lgbm_quantile, load_splits
    from outage.evaluation import conformal as cp
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X
    from outage.models import quantile as qm
    from outage.models.lgbm_point import Transform

    qcfg = qcfg or load_lgbm_quantile()
    taus = list(qcfg.quantiles)
    split = time_split(panel, final=True)
    train, test = panel.iloc[split.train], panel.iloc[split.test]
    fs = feature_set(panel.columns, LGBM[0])
    X_tr, X_te = make_X(train, fs), make_X(test, fs)
    tf = Transform(LGBM[1], qcfg.log_eps)
    y_tr = train[qcfg.target].to_numpy(float)
    z_tr = tf.forward(y_tr)
    st = qm.tree_settings().loc[LGBM]
    params = {k: int(st[k]) for k in ("num_leaves", "min_child_samples")}
    folds = cp.year_folds(train["issue_time"], load_splits().time_split.model_years)
    Qs, Qo_s = [], []
    for seed in qcfg.seeds:
        r = rounds[seed]
        cols = []
        for tau in taus:
            mod = qm.make_model(qcfg, params, tau, seed)
            mod.set_params(n_estimators=max(1, int(r[tau])))
            mod.fit(X_tr, z_tr)
            cols.append(mod.predict(X_te))
        Qs.append(tf.inverse(np.sort(np.column_stack(cols), axis=1)))
        Qo_s.append(qm.oof_quantiles(X_tr, z_tr, folds, qcfg, params, r, tf, seed))
        print(f"  lgbmq_{LGBM[0]}_{LGBM[1]} seed {seed} done", flush=True)
    name = qm.model_name(*LGBM) + QAVG
    out, shifts = corrected(name, qm.combine_seeds(Qs, taus, "qavg"),
                            qm.combine_seeds(Qo_s, taus, "qavg"), y_tr, taus, scale,
                            qcfg.log_eps)  # fmt: skip
    return quantile_frame(keys(test, qcfg.target), out, taus), pd.DataFrame(shifts)


def cnn_part(panel: pd.DataFrame, grids: dict, epochs: dict, scales: dict, ccfg=None) -> tuple:
    """CNN and MLP on 2019-2023 -> 2024 quantiles of ``_qavg`` and ``_qavg_cp``."""
    from outage.config import load_cnn, load_lgbm_quantile, load_splits
    from outage.evaluation import conformal as cp
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X
    from outage.models import cnn
    from outage.models import quantile as qm
    from outage.models.lgbm_point import Transform

    ccfg = ccfg or load_cnn()
    taus = list(load_lgbm_quantile().quantiles)
    tf = Transform("log", ccfg.log_eps)
    split = time_split(panel, final=True)
    tr_idx, te_idx = split.train, split.test
    if (grids["coverage"][np.concatenate([tr_idx, te_idx])] < 1).any():
        raise ValueError("rows without complete ERA5 patches: finish `make era5` / `make grids`")
    train, test = panel.iloc[tr_idx], panel.iloc[te_idx]
    fs = feature_set(panel.columns, ccfg.feature_set)
    Xt_tr, Xt_te = make_X(train, fs), make_X(test, fs)
    G_tr, G_te = grids["X"][tr_idx], grids["X"][te_idx]
    channels = list(grids["channels"])
    y_tr = train[ccfg.target].to_numpy(float)
    z_tr = tf.forward(y_tr)
    z_te = tf.forward(test[ccfg.target].to_numpy(float))
    folds = cp.year_folds(train["issue_time"], load_splits().time_split.model_years)
    forecasts, shift_rows = {}, []
    for variant in ccfg.variants:
        use_grid = variant == "cnn"
        name = cnn.model_name(variant, ccfg)
        prep = cnn.fit_prep(Xt_tr, G_tr if use_grid else None, channels, ccfg)
        d_tr = cnn.Data(prep.grid(G_tr) if use_grid else None, prep.tab(Xt_tr), z_tr)
        d_te = cnn.Data(prep.grid(G_te) if use_grid else None, prep.tab(Xt_te), z_te)
        Qs, Qo_s = [], []
        for seed in ccfg.seeds:
            ep = epochs[(name, seed)]
            m, _, _ = cnn.fit_net(variant, d_tr, None, taus, ccfg, seed, epochs=ep)
            Qs.append(cnn.predict(m, d_te, tf))
            Qo_s.append(cnn.oof_net(variant, Xt_tr, G_tr, z_tr, folds, channels, taus, tf, ccfg,
                                    seed, ep))  # fmt: skip
            print(f"  {name} seed {seed}: {ep} epochs", flush=True)
        qname = name + QAVG
        out, rows = corrected(qname, qm.combine_seeds(Qs, taus, "qavg"),
                              qm.combine_seeds(Qo_s, taus, "qavg"), y_tr, taus, scales[qname],
                              ccfg.log_eps)  # fmt: skip
        forecasts.update(out)
        shift_rows += rows
    return quantile_frame(keys(test, ccfg.target), forecasts, taus), pd.DataFrame(shift_rows)


def run_part(part: str) -> None:
    """Entry point of one subprocess: fit one model family, write its 2024 quantiles."""
    panel = pd.read_parquet(paths.PANEL)
    if part == "lgbm":
        rounds, scale = frozen_lgbm()
        pred, shifts = lgbm_part(panel, rounds, scale)
    else:
        clash = [m for m in ("lightgbm", "sklearn") if m in sys.modules]
        if clash:  # their OpenMP libraries next to PyTorch's segfault on macOS
            raise RuntimeError(f"{clash} imported in the CNN process; keep those imports lazy")
        from outage.features import grids as gr

        epochs, scales = frozen_cnn()
        pred, shifts = cnn_part(panel, gr.load(panel=panel), epochs, scales)
    d = part_dir()
    d.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(d / f"{part}_test.parquet", index=False)
    shifts.to_parquet(d / f"{part}_shifts.parquet", index=False)


# --------------------------------------------------------------------------- 3-4. score
def crps_losses(df: pd.DataFrame, models, taus, target: str) -> dict:
    from outage.evaluation.crps import crps_quantiles
    from outage.models.quantile import col

    y = df[target].to_numpy(float)
    return {n: crps_quantiles(y, df[[col(n, t) for t in taus]].to_numpy(float), taus)
            for n in models}  # fmt: skip


def point_losses(point: pd.DataFrame, target: str) -> dict:
    y = point[target].to_numpy(float)
    return {c: np.abs(point[c].to_numpy(float) - y) for c in point.columns
            if c.startswith(("lgbm_", "climatology_", "persistence"))}  # fmt: skip


def _aligned(a: pd.DataFrame, b: pd.DataFrame, what: str) -> None:
    for k in ("storm_id", "fips"):
        if not np.array_equal(a[k].to_numpy(), b[k].to_numpy()):
            raise RuntimeError(f"{what}: rows are not aligned with the test rows")


def validation_losses(taus, target: str) -> tuple[pd.DataFrame, dict]:
    """The 2023 rows and per-row losses of the same forecasts, from the Phase 3 result files."""
    m = paths.METRICS_DIR
    point = pd.read_parquet(m / "predictions_val.parquet")
    base = keys(point, target)
    losses = point_losses(point, target)
    for f in ("quantile_predictions_val.parquet", "quantile_ensemble_predictions_val.parquet",
              "cnn_predictions_val.parquet"):  # fmt: skip
        p = pd.read_parquet(m / f)
        _aligned(base, p, f)
        names = {c.split("@")[0] for c in p.columns if "@" in c}
        losses.update(crps_losses(p, names - set(losses), taus, target))
    return base, losses


def score(test: pd.DataFrame, models, taus, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from outage.models import quantile as qm

    y = test[target].to_numpy(float)
    rows, calib = [], []
    for n in models:
        Q = test[[qm.col(n, t) for t in taus]].to_numpy(float)
        r, qc = qm.scores(n, y, Q, taus, crps_losses(test, [n], taus, target)[n])
        rows.append(r)
        calib.append(qc)
    return pd.DataFrame(rows), pd.concat(calib, ignore_index=True)


def side_by_side(val_diffs: pd.DataFrame, test_diffs: pd.DataFrame) -> pd.DataFrame:
    from outage.evaluation.final_test import holds

    k = ["model", "reference", "metric"]
    out = val_diffs[k + ["rel_pct", "verdict"]].merge(
        test_diffs[k + ["diff", "rel_pct", "lo", "hi", "verdict"]], on=k, suffixes=("_val", "_test")
    )
    out["holds"] = [holds(v, t) for v, t in zip(out["verdict_val"], out["verdict_test"],
                                                strict=True)]  # fmt: skip
    return out


def evaluate(panel: pd.DataFrame, parts: dict[str, pd.DataFrame], ecfg=None, qcfg=None):
    """Join the parts with climatology and the point models, score, bootstrap. Returns
    (test predictions, scores, calibration, coverage CIs, 2023-vs-2024 verdicts, test diffs)."""
    from outage.config import load_baselines, load_evaluation, load_lgbm_quantile
    from outage.evaluation import calibration as cal
    from outage.evaluation.bootstrap import bootstrap_losses
    from outage.evaluation.splits import time_split
    from outage.models import quantile as qm

    ecfg, qcfg = ecfg or load_evaluation(), qcfg or load_lgbm_quantile()
    taus, target = list(qcfg.quantiles), qcfg.target
    split = time_split(panel, final=True)
    train, test_rows = panel.iloc[split.train], panel.iloc[split.test]
    base = keys(test_rows, target)
    cols = []
    for p, df in parts.items():
        _aligned(base, df, f"{p} part")
        cols.append(df[[c for c in df.columns if "@" in c]])
    _, Q_c = qm.climatology_dist(train, test_rows, target, taus,
                                 load_baselines().climatology.min_storms)  # fmt: skip
    clim = quantile_frame(base.iloc[:, :0], {"climatology_dist": Q_c}, taus)
    test = pd.concat([base, *cols, clim], axis=1)
    models = list(dict.fromkeys(c.split("@")[0] for c in test.columns if "@" in c))

    point = pd.read_parquet(paths.METRICS_DIR / "predictions_test.parquet")
    _aligned(base, point, "predictions_test.parquet")
    summary, calib = score(test, models, taus, target)
    losses = {**crps_losses(test, models, taus, target), **point_losses(point, target)}

    b = ecfg.bootstrap
    boot = {"n_resamples": b.n_resamples, "seed": b.seed, "level": b.level}
    pairs = list(ecfg.final_dist_comparisons)
    missing = sorted({n for p in pairs for n in p} - set(losses))
    if missing:
        raise KeyError(
            f"final_dist_comparisons name forecasts the test has no losses for: {missing}"
        )
    _, diffs = bootstrap_losses(test["storm_id"], test[target], losses, pairs, **boot)
    vbase, vlosses = validation_losses(taus, target)
    vpairs = [p for p in pairs if set(p) <= set(vlosses)]
    _, vdiffs = bootstrap_losses(vbase["storm_id"], vbase[target], vlosses, vpairs, **boot)
    ci = pd.concat(
        [cal.coverage_bootstrap(test["storm_id"], test[target],
                                test[[qm.col(n, t) for t in taus]].to_numpy(float), taus,
                                **boot).assign(model=n)
         for n in models if n.endswith(CP) or n == "climatology_dist"],
        ignore_index=True,
    )  # fmt: skip
    return test, summary, calib, ci, side_by_side(vdiffs, diffs), diffs


# --------------------------------------------------------------------------- main
def main(argv=None) -> None:
    from outage.config import (
        config_hash,
        load_cnn,
        load_evaluation,
        load_features,
        load_grids,
        load_lgbm_quantile,
        load_splits,
    )

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="overwrite existing test results")
    ap.add_argument("--part", choices=PARTS, help=argparse.SUPPRESS)  # internal: one subprocess
    a = ap.parse_args(argv)
    if a.part:
        run_part(a.part)
        return

    done = paths.METRICS_DIR / RESULT
    if done.exists() and not a.rerun:
        raise SystemExit(
            f"{done.relative_to(paths.ROOT)} exists: the 2024 test of the Phase 3 forecasts has "
            "been run. Rerunning is only for reproducing it (same code, same config): --rerun."
        )
    from outage.evaluation.splits import time_split
    from outage.features import grids as gr

    frozen_lgbm(), frozen_cnn()  # fail before any fitting if a frozen file is stale or missing
    panel = pd.read_parquet(paths.PANEL)
    split = time_split(panel, final=True)
    rc = range_checks(panel, gr.load(panel=panel), split)
    print("Out-of-range check, 2024 vs 2019-2023 (features only; ~2% expected by construction):")
    print(rc.head(6).round(3).to_string(index=False), flush=True)
    from outage.evaluation.final_test import MAX_EXCESS_PP

    bad = rc[rc["excess_pp"] > MAX_EXCESS_PP]
    if not bad.empty:
        raise RuntimeError(f"features far outside their training range in 2024: "
                           f"{list(bad['feature'])}. Investigate before testing.")  # fmt: skip

    for part in PARTS:  # separate processes: LightGBM and PyTorch must not share one
        print(f"\nRefitting the {part} models on 2019-2023 (frozen settings)...", flush=True)
        subprocess.run([sys.executable, "-m", "outage.evaluation.final_test_dist", "--part", part],
                       check=True)  # fmt: skip
    parts = {p: pd.read_parquet(part_dir() / f"{p}_test.parquet") for p in PARTS}
    shifts = pd.concat([pd.read_parquet(part_dir() / f"{p}_shifts.parquet") for p in PARTS])
    ecfg, qcfg = load_evaluation(), load_lgbm_quantile()
    test, summary, calib, ci, cmp, diffs = evaluate(panel, parts, ecfg, qcfg)

    h = config_hash(load_splits(), load_features(), qcfg, load_cnn(), load_grids(), ecfg)
    m = paths.METRICS_DIR
    qcols = [c for c in test.columns if "@" in c]
    test.astype({c: "float32" for c in qcols}).assign(config_hash=h).to_parquet(
        m / "quantile_predictions_test.parquet", index=False
    )
    files = {"dist_test": summary, "dist_calibration_test": calib, "dist_coverage_ci_test": ci,
             "dist_bootstrap_test": diffs, "dist_conformal_shifts_test": shifts,
             "range_check_dist_test": rc}  # fmt: skip
    for f, df in files.items():
        df.assign(config_hash=h).to_parquet(m / f"{f}.parquet", index=False)

    from outage.viz import calibration as viz

    b = ecfg.bootstrap
    table = viz.curve(test, FIGURE_MODELS, list(qcfg.quantiles), target=qcfg.target,
                      n_resamples=b.n_resamples, seed=b.seed, level=b.level)  # fmt: skip
    table.assign(config_hash=h).to_parquet(m / "calibration_curve_test.parquet", index=False)
    fig = paths.FIGURES_DIR / "calibration_test.png"
    viz.plot(table, fig, "2024 test storms")

    pd.set_option("display.width", 200)
    point = pd.read_parquet(m / "predictions_test.parquet")
    pl = point_losses(point, qcfg.target)
    show = pd.concat([summary, pd.DataFrame([{"model": k, "crps": v.mean()} for k, v in pl.items()
                                             if k in ("lgbm_full_log", "lgbm_full_raw")])],
                     ignore_index=True)  # fmt: skip
    for c in ("crps", "crps_top_decile", "mae_median", "width_80"):
        show[c] = (100 * show[c]).round(3)
    for c in ("cover_50", "cover_80", "cover_90", "below_q95", "below_q99"):
        show[c] = (100 * show[c]).round(1)
    show["calibration_error"] = (100 * show["calibration_error"]).round(2)
    print(f"\n2024 test: {len(test)} rows, {test['storm_id'].nunique()} storms. CRPS in percentage "
          "points of customers (point models: CRPS = MAE).")  # fmt: skip
    cols = ["model", "crps", "crps_top_decile", "mae_median", "calibration_error", "cover_50",
            "cover_80", "cover_90", "below_q95", "below_q99", "width_80"]  # fmt: skip
    print(show[cols].to_string(index=False))
    c = ci.copy()
    for k in ("value", "lo", "hi"):
        c[k] = (100 * c[k]).round(1)
    c["shown"] = (
        c["value"].astype(str) + " [" + c["lo"].astype(str) + ", " + c["hi"].astype(str) + "]"
    )
    print("\nCoverage with storm-bootstrap 95% intervals (%, nominal in the metric name):")
    print(c.pivot(index="model", columns="metric", values="shown").to_string())
    out = cmp.assign(
        val=cmp["rel_pct_val"].map("{:+.1f}%".format) + " " + cmp["verdict_val"],
        test=cmp["rel_pct_test"].map("{:+.1f}%".format) + " " + cmp["verdict_test"],
    )
    print(
        "\nVerdicts, 2023 validation vs 2024 test (negative = model better, 95% storm bootstrap):"
    )
    print(out[["model", "reference", "metric", "val", "test", "holds"]].to_string(index=False))
    out.assign(config_hash=h).to_parquet(done, index=False)
    n = out["holds"].value_counts()
    print(
        f"\n{n.get('same', 0)} of {len(out)} verdicts the same on 2024, "
        f"{n.get('changed', 0)} changed, {n.get('REVERSED', 0)} reversed. Figure: {fig}"
    )


if __name__ == "__main__":
    main()
