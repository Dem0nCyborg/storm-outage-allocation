"""Phase 6 on 2023: regret of every crew policy against the hindsight oracle.

Inputs (``decision/inputs.py``): the 2023 storms with 2+ counties; Phase 3 validation forecasts
(trained on 2019-2022), the Phase 4 copula fitted on 2019-2022 (``fit_train_random.npz``), the
Phase 5 restoration models fitted on 2019-2022 (``train_<model>.pkl``). Settings:
``config/decision.yaml`` (fixed 2026-11-29 before any run). Nothing is chosen here: 2023 is the
first look; 2024 is run once with the same code (``evaluation/final_test_decision.py``).

Run ``python -m outage.evaluation.decision_val`` (``make decision``). Writes to results/metrics/:
decision_regret_val.parquet (per storm x setting x mode x policy), decision_summary_val.parquet,
decision_bootstrap_val.parquet, decision_robustness_val.parquet.
"""

from __future__ import annotations

import argparse

import pandas as pd

from outage import paths
from outage.config import load_decision, load_evaluation
from outage.decision.inputs import load_block
from outage.evaluation import regret as rg

FILES = ("regret", "summary", "bootstrap", "robustness")


def decision_hash() -> str:
    from outage.config import config_hash, load_copula, load_lgbm_quantile
    from outage.models import restoration as R

    return (
        config_hash(load_decision(), load_copula(), load_lgbm_quantile(), load_evaluation())
        + "-"
        + R.input_hash()
    )


def run_block(block: str, processes: int | None = None, log=print) -> dict[str, pd.DataFrame]:
    cfg, b = load_decision(), load_evaluation().bootstrap
    storms, consts = load_block(block, cfg, log=log)
    log(
        f"training constants: own-crew capacity {consts['local_capacity']:.4f} of customers, "
        f"{consts['customers_per_crew']:.1f} customers per crew"
    )
    log("experiment matrix:")
    reg = rg.run_matrix(storms, consts, cfg, processes=processes, log=log)
    reg = reg.assign(
        local_capacity=consts["local_capacity"], customers_per_crew=consts["customers_per_crew"]
    )
    log("summaries and storm bootstrap ...")
    summ = rg.summary_table(reg, cfg)
    boot = rg.bootstrap_regret(reg, cfg, b.n_resamples, b.seed, b.level)
    return {"regret": reg, "summary": summ, "bootstrap": boot, "robustness": rg.robustness(boot)}


STORM_COLUMNS = ["storm_id", "n_counties", "storm_type", "total_out"]
DERIVED = ["damage", "regret", "regret_pct", "local_capacity", "customers_per_crew"]


def compact(reg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-row table without derivable columns, one row per storm): keeps results files small;
    :func:`expand` rebuilds the full table exactly."""
    storms = reg[STORM_COLUMNS].drop_duplicates("storm_id").reset_index(drop=True)
    consts = reg[["local_capacity", "customers_per_crew"]].iloc[0]
    storms = storms.assign(**consts.to_dict())
    rows = reg.drop(columns=[c for c in STORM_COLUMNS[1:] + DERIVED if c in reg])
    rows["storm_id"] = rows["storm_id"].astype("category")
    return rows, storms


def expand(rows: pd.DataFrame, storms: pd.DataFrame) -> pd.DataFrame:
    d = rows.assign(storm_id=rows["storm_id"].astype(str)).merge(
        storms, on="storm_id", how="left", validate="m:1"
    )
    d["damage"] = d["oracle_damage"] + d["regret_raw"]
    d["regret"] = d["regret_raw"].clip(lower=0.0)
    d["regret_pct"] = (100 * d["regret"] / d["oracle_damage"]).where(d["oracle_damage"] > 0, 0.0)
    return d


def write(tables: dict[str, pd.DataFrame], suffix: str, h: str) -> None:
    m = paths.METRICS_DIR
    rows, storms = compact(tables["regret"])
    out = {"regret": rows, "storms": storms} | {k: tables[k] for k in FILES if k != "regret"}
    for name, df in out.items():
        df.assign(config_hash=h).to_parquet(
            m / f"decision_{name}_{suffix}.parquet", index=False, compression="zstd"
        )


def read(suffix: str, h: str | None = None) -> dict[str, pd.DataFrame]:
    """The tables :func:`write` stored, with the full per-storm regret table rebuilt."""
    m = paths.METRICS_DIR
    t = {
        k: pd.read_parquet(m / f"decision_{k}_{suffix}.parquet")
        for k in ("regret", "storms", *FILES[1:])
    }
    if h is not None:
        for k, df in t.items():
            if set(df["config_hash"]) != {h}:
                got = set(df["config_hash"])
                raise RuntimeError(
                    f"decision_{k}_{suffix}.parquet was made under config {got}, now {h}: "
                    "rerun `make decision`"
                )
    t = {k: df.drop(columns="config_hash") for k, df in t.items()}
    t["regret"] = expand(t.pop("regret"), t.pop("storms"))
    return t


def report(t: dict[str, pd.DataFrame], year: str) -> None:
    cfg = load_decision()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    s, b = t["summary"], t["boot"] if "boot" in t else t["bootstrap"]
    main = s[(s["run"] == "main")]
    n = int(main["n_storms"].iloc[0])
    print(
        f"\n{year}: {n} storms with {cfg.min_counties}+ counties. Total regret, % of the "
        "oracle's customer-hours (lower = better):"
    )
    for mode in rg.MODES:
        for r in (cfg.restoration_model, cfg.restoration_sensitivity):
            x = main[(main["mode"] == mode) & (main["restoration"] == r)]
            piv = x.pivot_table(
                index=["elasticity", "budget"],
                columns="policy",
                values="total_regret_pct",
                observed=True,
            )
            piv = piv.reindex(columns=[c for c in cfg.policies if c in piv.columns])
            print(f"\n[{mode}, restoration {r}]")
            print(piv.round(2).to_string())
    x = main[(main["mode"] == "recourse") & (main["restoration"] == cfg.restoration_model)]
    piv = x.pivot_table(
        index=["elasticity", "budget"], columns="policy", values="reserve_share", observed=True
    )
    print("\nRecourse mode: average share of the budget held in reserve")
    print(piv.round(3).to_string())

    rob = t["robustness"]
    print(
        "\nVerdicts over the main run (each comparison: 30 settings = 3 elasticities x 5 "
        "budget shares x 2 restoration inputs; 'robust' = same clear verdict in all):"
    )
    print(rob.round(2).to_string(index=False))

    e0 = cfg.elasticity_main
    k = (b["elasticity"] == e0) & (b["restoration"] == cfg.restoration_model)
    show = [
        "run",
        "budget_kind",
        "budget",
        "lambda_mult",
        "delta",
        "truth",
        "model",
        "reference",
        "model_total_pct",
        "reference_total_pct",
        "rel_pct",
        "lo",
        "hi",
        "wilcoxon_p",
        "verdict",
    ]
    print(f"\nAll comparisons at e = {e0}, {cfg.restoration_model} (sensitivity runs included):")
    print(b.loc[k, show].round(3).to_string(index=False))

    g = [c for c in s.columns if c.startswith("total_regret_pct_")]
    x = s[
        (s["run"] == "main")
        & (s["elasticity"] == e0)
        & (s["budget"] == 1.0)
        & (s["restoration"] == cfg.restoration_model)
    ]
    print(f"\nBy storm size and top decile (e = {e0}, budget share 1, {cfg.restoration_model}):")
    print(
        x[["mode", "policy", "total_regret_pct", "mean_regret_pct", *g]]
        .round(2)
        .to_string(index=False)
    )

    reg = t["regret"]
    pre = reg[(reg["mode"] == "prepositioned") & (reg["run"] == "main")]
    a = pre[pre["policy"] == "dist_copula"].set_index([*rg.KEYS, "storm_id"])["damage"]
    c = pre[pre["policy"] == "dist_independent"].set_index([*rg.KEYS, "storm_id"])["damage"]
    gap = (a / c - 1).abs()
    print(
        f"\nPre-positioned copula vs independent (expected: Monte Carlo noise only): per-storm "
        f"damage differs by median {100 * gap.median():.3f}%, 99th pct "
        f"{100 * gap.quantile(0.99):.3f}%"
    )
    bad = int((~reg["converged"].astype(bool)).sum())
    neg = reg["regret_raw"].min()
    print(
        f"SLSQP not converged (best plan kept, never worse than pre-positioned): {bad} of "
        f"{(reg['mode'] == 'recourse').sum()} recourse plans; smallest raw regret {neg:.3g} "
        "(must be >= 0 up to rounding)"
    )
    st = reg[
        (reg["run"] == "main")
        & (reg["elasticity"] == e0)
        & (reg["budget"] == 1.0)
        & (reg["restoration"] == cfg.restoration_model)
    ]
    piv = st.pivot_table(
        index="storm_type",
        columns=["mode", "policy"],
        values="regret_pct",
        aggfunc="mean",
        observed=True,
    )
    cnt = st.groupby("storm_type", observed=True)["storm_id"].nunique().rename("storms")
    print(f"\nStorm-average regret % by storm type (e = {e0}, share 1):")
    print(pd.concat([cnt, piv.round(1)], axis=1).to_string())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args(argv)
    h = decision_hash()
    t = run_block("val", a.processes)
    write(t, "val", h)
    report(t, "2023")
    print(f"\nwrote decision_*_val.parquet (config {h})")


if __name__ == "__main__":
    main()
