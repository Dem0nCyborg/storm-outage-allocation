"""The one-time 2024 test of the Phase 5 restoration model. Run it ONCE, after Phase 5 is settled.

Same protocol as the Phase 2-4 tests; nothing here is chosen on 2024:

1. **Frozen from 2023:** the chosen model (``restoration_choice_val.parquet``) and every
   candidate's settings (``restoration_tuning_val.parquet``: lifelines penalty; LightGBM grid
   point and the number of rounds early stopping picked). Their config hash must match.
2. **Refitted on 2019-2023** with those settings and no validation block (follow-up of the
   training labels ends on Jan 1 2024). Every candidate and every no-``post_*`` ablation is
   refitted, so each 2023 comparison has its 2024 counterpart.
3. **2024 labels** under the same rules (next-storm censoring; the data end at 2024).
   Scored with the true peak, and with the Phase 3 2024 forecast median
   (``quantile_predictions_test.parquet``, ``lgbmq_full_log_qavg_cp``) in its place.
4. Same metrics and storm bootstrap as on 2023, each verdict next to its 2023 verdict.

``--rehearse`` runs the whole pipeline with 2023 standing in for the test year (fitting on
2019-2022 only) and writes nothing; it must reproduce the 2023 scores. Refuses to overwrite
existing results unless --rerun is given.

Run: ``python -m outage.evaluation.final_test_restoration`` (``make final-restoration``, ~1 min).
Writes to results/metrics/: restoration_predictions_test.parquet, restoration_scores_test.parquet,
restoration_bootstrap_test.parquet, restoration_final_summary_test.parquet; and the refitted
models to models/restoration/final_<model>.pkl (for Phase 6).
"""

from __future__ import annotations

import argparse

import pandas as pd

from outage import paths
from outage.evaluation import restoration_val as rv
from outage.models import restoration as R

RESULT = "restoration_final_summary_test.parquet"
FORECAST_FILE_TEST = "quantile_predictions_test.parquet"


def frozen(h: str) -> tuple[str, dict[str, dict]]:
    m = paths.METRICS_DIR
    choice = pd.read_parquet(m / rv.CHOICE_VAL)
    tuning = pd.read_parquet(m / R.TUNING_VAL)
    for df, name in ((choice, rv.CHOICE_VAL), (tuning, R.TUNING_VAL)):
        if set(df["config_hash"]) != {h}:
            raise ValueError(f"{name} has config {set(df['config_hash'])}, now {h}")
    chosen = choice.loc[choice["chosen"], "model"]
    if len(chosen) != 1:
        raise ValueError(f"{rv.CHOICE_VAL} must mark exactly one chosen model")
    return str(chosen.iloc[0]), R.frozen_params(tuning)


def refit(frame, tr_rows, boundary, settings, cfg, pcfg, log=print) -> tuple[dict, pd.DataFrame]:
    """Every candidate and ablation with its frozen settings, on tr_rows."""
    tr = frame.iloc[tr_rows]
    lab = R.survival_labels(tr, boundary, cfg)
    models = {}
    for ablation in (False, True):
        cols = R.feature_columns(frame.columns, cfg, ablation=ablation)
        for name in cfg.models:
            if ablation and name.startswith("median_"):
                continue
            key = f"{name}__no_post" if ablation else name
            models[key] = R.fit_fixed(name, tr, lab, cols, cfg, pcfg, settings.get(key, {}))
            log(f"  {key:<24} {models[key].params}")
    return models, lab


def test_forecast_hash() -> str:
    from outage.evaluation.final_test_copula import test_hash

    return test_hash()


def verdicts_side_by_side(val_diffs: pd.DataFrame, test_diffs: pd.DataFrame) -> pd.DataFrame:
    k = ["model", "reference", "metric"]
    v = val_diffs[[*k, "rel_pct", "verdict"]].rename(
        columns={"rel_pct": "rel_pct_2023", "verdict": "verdict_2023"}
    )
    t = test_diffs[[*k, "diff", "rel_pct", "lo", "hi", "model_better_pct", "verdict"]].rename(
        columns={"rel_pct": "rel_pct_2024", "verdict": "verdict_2024"}
    )
    out = v.merge(t, on=k, how="inner")
    out["changed"] = out["verdict_2023"] != out["verdict_2024"]
    opposite = {("model better", "reference better"), ("reference better", "model better")}
    out["reversed"] = [
        (a, b) in opposite for a, b in zip(out["verdict_2023"], out["verdict_2024"], strict=True)
    ]
    return out


def main(argv=None) -> None:
    from outage.config import load_evaluation, load_lgbm_point, load_restoration, load_splits
    from outage.evaluation.splits import time_split

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="overwrite an existing 2024 result")
    ap.add_argument(
        "--rehearse",
        action="store_true",
        help="2023 stands in for the test year; nothing is written",
    )
    a = ap.parse_args(argv)
    m = paths.METRICS_DIR
    if not a.rehearse and (m / RESULT).exists() and not a.rerun:
        raise SystemExit(
            f"{RESULT} exists: the 2024 restoration test has been run. Use --rerun only "
            "for a deliberate, logged rerun."
        )
    cfg, pcfg, ecfg, sc = load_restoration(), load_lgbm_point(), load_evaluation(), load_splits()
    h = R.input_hash()
    chosen, settings = frozen(h)
    val_boot = pd.read_parquet(m / rv.BOOTSTRAP_VAL)
    rv.check_hash(val_boot, rv.BOOTSTRAP_VAL)
    val_diffs = val_boot.loc[val_boot["kind"] == "diff"]

    panel = pd.read_parquet(paths.PANEL)
    print("building restoration inputs ...", flush=True)
    frame = R.build_frame(panel, cfg)
    tz = frame["issue_time"].dt.tz
    tsc = sc.time_split
    if a.rehearse:
        s = time_split(frame)
        tr_rows, te_rows, year = s.train, s.val, "2023 (rehearsal)"
        boundary_tr = pd.Timestamp(min(tsc.val_years), 1, 1, tz=tz)
        boundary_te = pd.Timestamp(min(tsc.test_years), 1, 1, tz=tz)
        fc_file = R.FORECAST_FILE_VAL
    else:
        s = time_split(frame, final=True)
        tr_rows, te_rows, year = s.train, s.test, "2024"
        boundary_tr, boundary_te = pd.Timestamp(min(tsc.test_years), 1, 1, tz=tz), None
        fc_file = FORECAST_FILE_TEST
        got = set(pd.read_parquet(m / fc_file, columns=["config_hash"])["config_hash"])
        if got != {test_forecast_hash()}:
            raise RuntimeError(f"{fc_file} has config {got}, not the Phase 3 test config")
    print(f"chosen on 2023: {chosen}; refitting with frozen settings:", flush=True)
    models, lab_tr = refit(frame, tr_rows, boundary_tr, settings, cfg, pcfg)
    lab_te = R.survival_labels(frame.iloc[te_rows], boundary_te, cfg)
    fpeak = R.forecast_median_peak(frame.loc[lab_te.index], fc_file, R.FORECAST_COLUMN)
    pred = R.prediction_table(frame, lab_te, models, fpeak)

    scores = rv.score_table(pred, cfg)
    order = list(cfg.models)
    keys = rv.model_keys(pred)
    pairs = rv.all_pairs(order) + [(k, f"{k}__no_post") for k in order if f"{k}__no_post" in keys]
    b = ecfg.bootstrap
    models_ci, diffs = rv.bootstrap_mae(pred, keys, pairs, b.n_resamples, b.seed, b.level)
    summary = verdicts_side_by_side(val_diffs, diffs).assign(chosen=chosen)

    pd.set_option("display.width", 200)
    n_obs, n_cens = int(pred["E"].sum()), int((~pred["E"]).sum())
    print(f"\n{year}: {n_obs} uncensored labels, {n_cens} censored, "
          f"{pred['storm_id'].nunique()} storms; trained on {len(lab_tr)} labels")  # fmt: skip
    show = ["model", "mae", "mae_top_peak", "mae_cust", "c_index", "mean_bias_pct"]
    print(scores[show].round(3).to_string(index=False))
    cols = ["model", "reference", "metric", "rel_pct_2023", "verdict_2023", "rel_pct_2024",
            "verdict_2024"]  # fmt: skip
    print(f"\nVerdicts 2023 -> {year} (chosen: {chosen}):")
    print(summary[cols].round(2).to_string(index=False))
    print(f"\n{len(summary)} verdicts: {(~summary['changed']).sum()} same, "
          f"{summary['changed'].sum()} changed, {summary['reversed'].sum()} reversed")  # fmt: skip

    if a.rehearse:
        val = pd.read_parquet(m / rv.SCORES_VAL).set_index("model")
        num = [c for c in scores.columns if c != "model" and c in val.columns]
        gap = (scores.set_index("model")[num] - val.loc[scores["model"], num]).abs().max().max()
        print(f"\nrehearsal: largest gap to the 2023 scores {gap:.2e}; nothing written")
        return
    for key, mod in models.items():
        R.save_model(mod, R.model_dir() / f"final_{key}.pkl", h)
    pred.assign(config_hash=h).to_parquet(m / "restoration_predictions_test.parquet", index=False)
    scores.assign(config_hash=h).to_parquet(m / "restoration_scores_test.parquet", index=False)
    out = pd.concat([models_ci.assign(kind="model"), diffs.assign(kind="diff")], ignore_index=True)
    out.assign(config_hash=h).to_parquet(m / "restoration_bootstrap_test.parquet", index=False)
    summary.assign(config_hash=h).to_parquet(m / RESULT, index=False)
    print(f"\nwrote restoration_*_test.parquet and {RESULT}; final models in {R.model_dir()}")


if __name__ == "__main__":
    main()
