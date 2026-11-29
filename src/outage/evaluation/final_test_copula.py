"""The one-time 2024 test of the Phase 4 copula. Run it ONCE, after Phase 4 is settled.

Same protocol as the Phase 2 and 3 tests; nothing here is chosen on 2024:

1. **Frozen from 2023:** the chosen structure (``copula_choice_val.parquet``), the PIT rule,
   the scenario count and seed (``config/models/copula.yaml``). Every frozen file's config hash
   must match the current config.
2. **Refitted on 2019-2023:** every structure's parameters (and the blend's kappa, leave-one-
   year-out over the five years), on percentiles of outcomes under forecasts that did not see
   them: 2019-2022 from the out-of-fold training forecasts (as before) and 2023 from the 2023
   validation forecasts (trained on 2019-2022). The out-of-fold 2019-2023 forecasts of the Phase 3
   test refit were not stored, and these are out-of-sample too.
3. **2024 forecasts:** ``lgbmq_full_log_qavg_cp`` from the Phase 3 test
   (``quantile_predictions_test.parquet``), unchanged.
4. Every structure is scored on the 2024 storms with 2+ counties, as on 2023; comparisons are
   bootstrapped over the 2024 storms and set next to their 2023 verdicts.

``--rehearse`` runs the whole pipeline with 2023 standing in for the test year (fitting on
2019-2022 only) and writes nothing: the code can be checked without touching 2024.
Refuses to overwrite existing results unless --rerun is given.

Run: ``python -m outage.evaluation.final_test_copula`` (``make final-copula``, ~2 min). Writes to
results/metrics/: copula_scores_test.parquet, copula_bootstrap_test.parquet,
copula_tail_test.parquet, copula_params_final.parquet, copula_final_summary_test.parquet; and the
refitted matrices to models/copula/fit_final_<tails>.npz (for Phase 6).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.evaluation import copula_val as cv
from outage.models import copula as cop

RESULT = "copula_final_summary_test.parquet"
TEST_FILE = paths.METRICS_DIR / "quantile_predictions_test.parquet"


def test_hash() -> str:
    """Config hash the Phase 3 test files carry (recipe of ``final_test_dist.py``)."""
    from outage.config import (
        config_hash,
        load_cnn,
        load_evaluation,
        load_features,
        load_grids,
        load_lgbm_quantile,
        load_splits,
    )

    return config_hash(
        load_splits(),
        load_features(),
        load_lgbm_quantile(),
        load_cnn(),
        load_grids(),
        load_evaluation(),
    )


def frozen_choice(h: str) -> str:
    choice = pd.read_parquet(paths.METRICS_DIR / "copula_choice_val.parquet")
    cop.check_hash_as(choice, h, "copula_choice_val.parquet")
    return str(choice.loc[choice["configured"], "chosen"].item())


def val_pits(val: pd.DataFrame, cfg, qcfg) -> pd.DataFrame:
    """Percentile intervals of the 2023 outcomes under the 2023 validation forecasts, in the
    layout of ``training_pits`` (fold = 2023)."""
    taus = list(qcfg.quantiles)
    lo, hi = cop.pit_bounds(val[qcfg.target], val[cop.qcols(cfg.marginal, taus)].to_numpy(), taus)
    out = val[["storm_id", "fips", "issue_time", qcfg.target]].reset_index(drop=True)
    return out.assign(fold=2023, lo=lo, hi=hi)


def fit_on(pits: pd.DataFrame, cfg, fips, D) -> cop.CopulaFit:
    pc = cfg.pit
    Z = cop.score_draws(pits["lo"], pits["hi"], pc.tails, pc.draws, pc.clip, pc.seed)
    return cop.fit_copula(cop.storm_blocks(pits, Z, fips), D, fips, cfg)


def verdicts_side_by_side(val_boot: pd.DataFrame, test_boot: pd.DataFrame) -> pd.DataFrame:
    """2023 and 2024 verdicts of the same comparisons, and whether they changed."""
    k = ["model", "reference", "metric"]
    v = val_boot[[*k, "rel_pct", "verdict"]].rename(
        columns={"rel_pct": "rel_pct_2023", "verdict": "verdict_2023"}
    )
    t = test_boot[[*k, "rel_pct", "lo", "hi", "model_better_pct", "verdict"]].rename(
        columns={"rel_pct": "rel_pct_2024", "verdict": "verdict_2024"}
    )
    out = v.merge(t, on=k, how="inner")
    out["changed"] = out["verdict_2023"] != out["verdict_2024"]
    opposite = {("model better", "reference better"), ("reference better", "model better")}
    out["reversed"] = [
        (a, b) in opposite for a, b in zip(out["verdict_2023"], out["verdict_2024"], strict=True)
    ]
    return out


def run(test: pd.DataFrame, pits: pd.DataFrame, cfg, qcfg, ecfg, chosen: str):
    """Refit every structure on `pits`, score `test`. Returns (fit, scores, tail, bootstrap)."""
    fips, D = cop.county_distances()
    fit = fit_on(pits, cfg, fips, D)
    ref = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    customers = test["fips"].map(ref).to_numpy(float)
    if np.isnan(customers).any():
        raise KeyError("test counties without a customer count")
    scores, tail = cv.score_storms(
        test, fit.R, fips, D, customers, cfg, list(qcfg.quantiles), cfg.structures
    )
    boot = cv.bootstrap_scores(scores, cfg.structures, ecfg.bootstrap)
    return fit, scores, tail, boot


def report(
    summary: pd.DataFrame, scores: pd.DataFrame, tail: pd.DataFrame, chosen: str, year: str
) -> None:
    pd.set_option("display.width", 170)
    mean = scores.groupby("structure", sort=False)[list(cv.METRICS)].mean()
    rel = 100 * (mean / mean.loc["independent"] - 1)
    print(
        f"\n{year}: {scores['storm_id'].nunique()} storms with 2+ counties "
        "(percent vs independence; negative = better):"
    )
    print(rel.round(2).to_string())
    s = summary[(summary["reference"] == "independent")]
    cols = ["model", "metric", "rel_pct_2023", "verdict_2023", "rel_pct_2024", "verdict_2024"]
    show = s[cols].copy()
    show[["rel_pct_2023", "rel_pct_2024"]] = show[["rel_pct_2023", "rel_pct_2024"]].round(2)
    print(f"\nEach structure vs independence, 2023 -> {year} (chosen on 2023: {chosen}):")
    print(show.to_string(index=False))
    print(
        f"\n{len(summary)} verdicts: {(~summary['changed']).sum()} same, "
        f"{summary['changed'].sum()} changed, {summary['reversed'].sum()} reversed"
    )
    t = tail[tail["structure"].isin(["independent", chosen])]
    piv = t.pivot_table(
        index=["group", "bin"], columns="structure", values="predicted_rate", sort=False
    )
    first = t[t["structure"] == chosen].set_index(["group", "bin"])
    piv.insert(0, "observed", first["observed_rate"])
    piv.insert(0, "n_pairs", first["n_pairs"])
    print(f"\nBoth counties above their own 90% quantile, {year} (share of pairs):")
    print(piv.round(4).to_string())


def main(argv=None) -> None:
    from outage.config import config_hash, load_copula, load_evaluation, load_lgbm_quantile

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
            f"{RESULT} exists: the 2024 copula test has been run. Use --rerun only "
            "for a deliberate, logged rerun."
        )

    cfg, qcfg, ecfg = load_copula(), load_lgbm_quantile(), load_evaluation()
    h = config_hash(cfg, qcfg)
    chosen = frozen_choice(h)
    val_boot = pd.read_parquet(m / "copula_bootstrap_val.parquet")
    cop.check_hash_as(val_boot, h, "copula_bootstrap_val.parquet")
    val_boot = val_boot[val_boot["tails"] == cfg.pit.tails]

    oof, shifts = pd.read_parquet(cop.OOF_FILE), pd.read_parquet(cop.SHIFTS_FILE)
    cop.check_hash(oof, cop.OOF_FILE.name)
    cop.check_hash(shifts, cop.SHIFTS_FILE.name)
    train_pits = cop.training_pits(oof, shifts, cfg, qcfg)
    keep = ["storm_id", "fips", "issue_time", qcfg.target, "fold", "lo", "hi"]
    val = cv.load_val(cfg, qcfg)
    if a.rehearse:
        test, pits, year = val, train_pits[keep], "2023 (rehearsal)"
    else:
        t = pd.read_parquet(TEST_FILE)
        got = set(t["config_hash"])
        if got != {test_hash()}:
            raise RuntimeError(
                f"{TEST_FILE.name} has config {got}, current {test_hash()}: the "
                "Phase 3 test files do not match this config"
            )
        qc = cop.qcols(cfg.marginal, qcfg.quantiles)
        test = t[["storm_id", "fips", "issue_time", qcfg.target, *qc]].reset_index(drop=True)
        test[qc] = test[qc].astype(float)
        pits = pd.concat([train_pits[keep], val_pits(val, cfg, qcfg)], ignore_index=True)
        year = "2024"
    print(f"chosen on 2023: {chosen}; refitting on {sorted(pits['fold'].unique())}", flush=True)
    fit, scores, tail, boot = run(test, pits, cfg, qcfg, ecfg, chosen)
    summary = verdicts_side_by_side(val_boot, boot).assign(chosen=chosen)
    report(summary, scores, tail, chosen, year)
    if a.rehearse:
        print("\nrehearsal: nothing written")
        return
    cop.save_fit(fit, cop.fit_dir() / f"fit_final_{cfg.pit.tails}.npz", h)
    for name, df in [
        ("copula_scores_test", scores),
        ("copula_tail_test", tail),
        ("copula_bootstrap_test", boot),
        ("copula_params_final", fit.params),
    ]:
        df.assign(config_hash=h).to_parquet(m / f"{name}.parquet", index=False)
    summary.assign(config_hash=h).to_parquet(m / RESULT, index=False)
    p = fit.params.set_index("structure").loc[chosen]
    print(f"\n{chosen} refitted on 2019-2023: sill {p['sill']:.3f}, length {p['length_km']:.0f} km")


if __name__ == "__main__":
    main()
