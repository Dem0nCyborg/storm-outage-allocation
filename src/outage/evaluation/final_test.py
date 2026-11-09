"""The one-time test on 2024. Run it ONCE, after everything else in Phase 2 is settled.

Nothing here is tuned on 2024:

1. Out-of-range check (features only, no labels): for every feature, the share of 2024 rows
   outside the 1st-99th percentile range of the 2019-2023 training rows. A feature far outside
   (more than ``MAX_EXCESS_PP`` points above the ~2% expected) stops the run, like
   ``hist_missing_frac_365d`` would have.
2. The four LightGBM models are refit on 2019-2023 with the settings chosen on 2023
   (``results/metrics/lgbm_point_val.parquet``: num_leaves, min_child_samples, and the number of
   boosting rounds early stopping found). The config must be unchanged since then (config hash).
3. Baselines are refit on 2019-2023; persistence uses outcomes known before each issue time.
4. Every model is scored on 2024, the configured comparisons are bootstrapped over the 240 test
   storms, and the verdicts are set next to the 2023 ones.

Refuses to overwrite existing test results unless --rerun is given.

Run: ``python -m outage.evaluation.final_test``. Writes results/metrics/*_test.parquet and the
final boosters to models/lgbm_point_final/.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths

MAX_EXCESS_PP = 10.0  # stop if a feature has this many more points of 2024 rows out of range
RESULT = "final_test_summary.parquet"


# --------------------------------------------------------------------------- 1. range check
def range_check(panel: pd.DataFrame, columns, ref_idx, test_idx) -> pd.DataFrame:
    """Per feature: % of reference and test rows outside the reference 1st-99th percentiles."""
    ref, test = panel.iloc[ref_idx], panel.iloc[test_idx]
    rows = []
    for c in columns:
        r = pd.to_numeric(ref[c], errors="coerce")
        t = pd.to_numeric(test[c], errors="coerce")
        lo, hi = r.quantile([0.01, 0.99])

        def out(s, lo=lo, hi=hi):
            return 100 * ((s < lo) | (s > hi)).mean()

        rows.append(
            {
                "feature": c,
                "ref_out_pct": out(r),
                "test_out_pct": out(t),
                "ref_median": r.median(),
                "test_median": t.median(),
            }
        )
    d = pd.DataFrame(rows)
    d["excess_pp"] = d["test_out_pct"] - d["ref_out_pct"]
    return d.sort_values("excess_pp", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- 2. frozen refit
def frozen_settings(cfg) -> pd.DataFrame:
    """Settings chosen on 2023; refuses if the config changed since they were chosen."""
    from outage.config import config_hash, load_features, load_splits

    f = paths.METRICS_DIR / "lgbm_point_val.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `make train` first")
    chosen = pd.read_parquet(f)
    now = config_hash(load_splits(), load_features(), cfg)
    if set(chosen["config_hash"]) != {now}:
        raise RuntimeError(
            f"config changed since the 2023 tuning (hash {set(chosen['config_hash'])} != {now}): "
            "rerun `make train` before the final test"
        )
    return chosen


def refit_and_predict(panel: pd.DataFrame, chosen: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    """Fit each model on 2019-2023 with its frozen settings; predict 2024. Baselines too."""
    from outage.config import load_baselines
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X
    from outage.models import lgbm_point as lp
    from outage.models.naive import fit_predict

    split = time_split(panel, final=True)
    train, test = panel.iloc[split.train], panel.iloc[split.test]
    out = test[["storm_id", "fips", "issue_time", cfg.target]].reset_index(drop=True)
    base_cfg = load_baselines().model_copy(update={"target": cfg.target})
    base_rows, base_preds, _ = fit_predict(panel, final=True, cfg=base_cfg)
    if not np.array_equal(base_rows["storm_id"].to_numpy(), out["storm_id"].to_numpy()):
        raise RuntimeError("baseline and LightGBM test rows are not aligned")
    out = out.assign(**base_preds)

    grid_keys = list(cfg.grid)
    models = {}
    for _, row in chosen.iterrows():
        fs_name, kind = row["feature_set"], row["transform"]
        fs = feature_set(panel.columns, fs_name)
        tf = lp.Transform(kind, cfg.log_eps)
        params = {k: int(row[k]) for k in grid_keys}
        model = lp.make_model(cfg, params)
        model.set_params(n_estimators=int(row["best_iteration"]))
        model.fit(make_X(train, fs), tf.forward(train[cfg.target].to_numpy(float)))
        out[f"lgbm_{fs_name}_{kind}"] = tf.inverse(model.predict(make_X(test, fs)))
        models[(fs_name, kind)] = model
    return out, models


# --------------------------------------------------------------------------- 3-4. score
def score(pred: pd.DataFrame, target: str) -> pd.DataFrame:
    from outage.evaluation.metrics import point_metrics

    keys = {"storm_id", "fips", "issue_time", target}
    return pd.DataFrame(
        [
            {"model": c, **point_metrics(pred[target], pred[c])}
            for c in pred.columns
            if c not in keys
        ]
    )


def compare_to_validation(test_diffs: pd.DataFrame) -> pd.DataFrame:
    """Test verdicts next to the 2023 validation verdicts, per comparison and metric."""
    keys = ["model", "reference", "metric"]
    val = pd.read_parquet(paths.METRICS_DIR / "bootstrap_diffs_val.parquet")
    m = val[keys + ["rel_pct", "verdict"]].merge(
        test_diffs[keys + ["rel_pct", "lo", "hi", "verdict"]], on=keys, suffixes=("_val", "_test")
    )
    m["holds"] = [holds(v, t) for v, t in zip(m["verdict_val"], m["verdict_test"], strict=True)]
    return m


def holds(val: str, test: str) -> str:
    """same / changed (clear <-> no clear difference) / REVERSED (clear in opposite directions)."""
    if val == test:
        return "same"
    if {val, test} == {"model better", "reference better"}:
        return "REVERSED"
    return "changed"


def run(panel: pd.DataFrame, cfg=None, ecfg=None, verbose: bool = True):
    from outage.config import load_evaluation, load_lgbm_point
    from outage.evaluation import bootstrap as bs
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set

    cfg = cfg or load_lgbm_point()
    ecfg = ecfg or load_evaluation()
    split = time_split(panel, final=True)

    rc = range_check(panel, feature_set(panel.columns, "full").columns, split.train, split.test)
    bad = rc[rc["excess_pp"] > MAX_EXCESS_PP]
    if verbose:
        print(
            "Out-of-range check, 2024 vs 2019-2023 (features only; ~2% expected by construction):"
        )
        print(rc.head(6).round(3).to_string(index=False))
    if not bad.empty:
        raise RuntimeError(
            f"features far outside their training range in 2024: {list(bad['feature'])}. "
            "Investigate before testing (see decisions.md, hist_missing_frac_365d)."
        )

    chosen = frozen_settings(cfg)
    pred, models = refit_and_predict(panel, chosen, cfg)
    metrics = score(pred, cfg.target)
    _, diffs = bs.run(pred, cfg=ecfg, target=cfg.target)
    return rc, chosen, pred, models, metrics, diffs


def main(argv=None) -> None:
    from outage.config import (
        config_hash,
        load_evaluation,
        load_features,
        load_lgbm_point,
        load_splits,
    )

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="overwrite existing test results")
    a = ap.parse_args(argv)
    done = paths.METRICS_DIR / RESULT
    if done.exists() and not a.rerun:
        raise SystemExit(
            f"{done.relative_to(paths.ROOT)} exists: the 2024 test has been run. Rerunning is only "
            "for reproducing it (same code, same config); use --rerun for that."
        )

    cfg, ecfg = load_lgbm_point(), load_evaluation()
    panel = pd.read_parquet(paths.PANEL)
    rc, chosen, pred, models, metrics, diffs = run(panel, cfg, ecfg)
    h = config_hash(load_splits(), load_features(), cfg, ecfg)

    m = paths.METRICS_DIR
    rc.assign(config_hash=h).to_parquet(m / "range_check_test.parquet", index=False)
    pred.assign(config_hash=h).to_parquet(m / "predictions_test.parquet", index=False)
    metrics.assign(config_hash=h).to_parquet(m / "metrics_test.parquet", index=False)
    diffs.assign(config_hash=h).to_parquet(m / "bootstrap_diffs_test.parquet", index=False)
    model_dir = paths.MODELS_DIR / "lgbm_point_final"
    model_dir.mkdir(parents=True, exist_ok=True)
    for (fs_name, kind), mod in models.items():
        mod.booster_.save_model(str(model_dir / f"{fs_name}_{kind}.txt"))

    pd.set_option("display.width", 200)
    print(f"\n2024 test block: {len(pred)} rows, {pred['storm_id'].nunique()} storms. "
          "Settings frozen from 2023:")  # fmt: skip
    print(chosen[["feature_set", "transform", *cfg.grid, "best_iteration"]].to_string(index=False))
    show = metrics.copy()
    for c in ("mae", "rmse", "mae_top_decile", "bias"):
        show[c] = (100 * show[c]).round(3)
    print("\nTest scores (percentage points of customers):")
    print(show[["model", "n", "mae", "rmse", "mae_top_decile", "bias"]].to_string(index=False))

    cmp = compare_to_validation(diffs)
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
        f"{n.get('changed', 0)} changed, {n.get('REVERSED', 0)} reversed."
    )


if __name__ == "__main__":
    main()
