"""Phase 7 failure analysis (roadmap 11.3): the storms where the distributional plan lost.

Per storm, at the headline setting (``config/report.yaml``): the regret difference (% of the
oracle's customer-hours, model minus reference) for each declared comparison, and storm
features computed from the block's own forecast files and truth:

=========================  ================================================================
log_counties               log of the storm's counties
log_customers_out          log10 of 1 + actual customers out (sum of county peaks)
rank_skill_median          Spearman of actual vs median-forecast customers out over counties
rank_skill_point           the same for LightGBM's point forecast
rank_skill_gap             rank_skill_point - rank_skill_median
county_spread              median over counties of log((q90 + 1e-4) / (q50 + 1e-4))
surprise                   log((actual total + 1) / (median-forecast total + 1))
concentration              n x sum of squared county shares of the actual outage (1 = even)
forecast_concentration     the same for the median forecast
=========================  ================================================================

Rank skills need 3+ counties (NaN otherwise, dropped from that test).

* ``describe``: losses / wins / ties and the mean gap by storm family, season, dominant state
  and size group.
* ``hypothesis_table``: Spearman of the regret difference with each declared hypothesis's
  feature, at every budget share and both restoration inputs; the headline rows carry the
  one-sided p-value in the declared direction and the Holm adjustment over the hypotheses.

``python -m outage.evaluation.failure`` (``make failure``) runs 2023 and writes
failure_{features,describe,hypotheses}_val.parquet. The one-time 2024 test is
:mod:`outage.evaluation.final_test_failure`.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.config import FailureCfg, ReportCfg, load_decision, load_report
from outage.evaluation import regret as rg
from outage.evaluation.full_eval import BLOCKS, family_of, read_block

STATES = {"34": "NJ", "36": "NY", "42": "PA"}
SEASONS = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "fall",
    10: "fall",
    11: "fall",
}
EPS = 1e-4
TABLES = ("features", "describe", "hypotheses")


# ---------------------------------------------------------------------------- features
def county_rows(block: str, storm_ids) -> pd.DataFrame:
    """One row per (storm, county): truth, median, q90 and the point forecast in customers."""
    from outage.decision.inputs import FORECAST_FILES

    cfg = load_decision()
    qfile, pfile = FORECAST_FILES[block]
    m = paths.METRICS_DIR
    med, q90 = f"{cfg.marginal}@0.5", f"{cfg.marginal}@0.9"
    q = pd.read_parquet(m / qfile, columns=["storm_id", "fips", "peak_frac", med, q90])
    pt = pd.read_parquet(m / pfile, columns=["storm_id", "fips", cfg.point_model])
    ref = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    d = q[q["storm_id"].isin(set(storm_ids))].merge(
        pt, on=["storm_id", "fips"], how="left", validate="1:1"
    )
    d["customers"] = d["fips"].map(ref).astype(float)
    if d["customers"].isna().any() or d[cfg.point_model].isna().any():
        raise ValueError("counties without customers or point forecasts")
    d = d.rename(columns={med: "q50", q90: "q90", cfg.point_model: "point"})
    for c in ("q50", "q90", "point"):
        d[c] = d[c].astype(float).clip(0, 1)
    d["out_true"] = d["peak_frac"] * d["customers"]
    d["out_med"] = d["q50"] * d["customers"]
    d["out_point"] = d["point"] * d["customers"]
    return d


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def _concentration(x) -> float:
    x = np.asarray(x, float)
    s = x.sum()
    return float(len(x) * ((x / s) ** 2).sum()) if s > 0 else np.nan


def storm_features(rows: pd.DataFrame, storms: pd.DataFrame, cfg: ReportCfg) -> pd.DataFrame:
    """Per storm (index storm_id): metadata and every feature in the module docstring."""
    out = []
    for sid, g in rows.groupby("storm_id", sort=True):
        tot, tot_med = g["out_true"].sum(), g["out_med"].sum()
        sm, sp = _spearman(g["out_true"], g["out_med"]), _spearman(g["out_true"], g["out_point"])
        out.append(
            {
                "storm_id": sid,
                "rank_skill_median": sm,
                "rank_skill_point": sp,
                "rank_skill_gap": sp - sm,
                "county_spread": float(np.median(np.log((g["q90"] + EPS) / (g["q50"] + EPS)))),
                "surprise": float(np.log((tot + 1) / (tot_med + 1))),
                "concentration": _concentration(g["out_true"]),
                "forecast_concentration": _concentration(g["out_med"]),
                "state": STATES.get(g["fips"].str[:2].mode().iloc[0], "other"),
                "check_total_out": tot,
            }
        )
    f = pd.DataFrame(out).set_index("storm_id")
    s = storms.set_index("storm_id")
    if not np.allclose(f["check_total_out"], s["total_out"].reindex(f.index), rtol=1e-9):
        raise ValueError("forecast files and Phase 6 storms disagree on customers out")
    f = f.drop(columns="check_total_out")
    f["n_counties"] = s["n_counties"].reindex(f.index)
    if (rows.groupby("storm_id").size().reindex(f.index) != f["n_counties"]).any():
        raise ValueError("county rows per storm differ from Phase 6")
    f["total_out"] = s["total_out"].reindex(f.index)
    f["storm_type"] = s["storm_type"].astype(str).reindex(f.index)
    f["family"] = family_of(f["storm_type"], cfg)
    f["month"] = pd.to_datetime(f.index.str[:8], format="%Y%m%d").month
    f["season"] = f["month"].map(SEASONS)
    f["size_group"] = rg.size_group(f["n_counties"].to_numpy(), load_decision().size_groups)
    f["log_counties"] = np.log(f["n_counties"])
    f["log_customers_out"] = np.log10(1 + f["total_out"])
    return f


# ---------------------------------------------------------------------------- differences
def regret_diff(
    reg: pd.DataFrame,
    model: str,
    reference: str,
    elasticity: float,
    budget: float,
    restoration: str,
) -> pd.DataFrame:
    """Per storm: regret % of model and reference and their difference (main run)."""
    x = reg[
        (reg["run"] == "main")
        & (reg["elasticity"] == elasticity)
        & (reg["budget"] == budget)
        & (reg["restoration"] == restoration)
    ]
    x = x.assign(name=x["policy"].astype(str) + "|" + x["mode"].astype(str))
    P = x.pivot(index="storm_id", columns="name", values="regret_pct")
    R = x.pivot(index="storm_id", columns="name", values="regret")
    return pd.DataFrame(
        {
            "model_pct": P[model],
            "reference_pct": P[reference],
            "diff": P[model] - P[reference],
            "diff_custh": R[model] - R[reference],
        }
    )


def outcome(diff: pd.Series, tol: float) -> pd.Series:
    return pd.Series(
        np.select([diff > tol, diff < -tol], ["lost", "won"], "tied"), index=diff.index
    )


def describe(F: pd.DataFrame, reg: pd.DataFrame, cfg: ReportCfg) -> pd.DataFrame:
    """Losses, wins and ties of each comparison, overall and by family / season / state / size."""
    h, fc = cfg.headline, cfg.failure
    rows = []
    for a, b in fc.comparisons:
        d = regret_diff(reg, a, b, h.elasticity, h.budget, h.restoration).reindex(F.index)
        o = outcome(d["diff"], fc.tie_tol)
        full = F.assign(all="all storms", diff=d["diff"], outcome=o, custh=d["diff_custh"])
        for by in ("all", "family", "season", "state", "size_group"):
            for g, x in full.groupby(by, sort=True):
                rows.append(
                    {
                        "model": a,
                        "reference": b,
                        "by": by,
                        "group": g,
                        "n_storms": len(x),
                        "lost": int((x["outcome"] == "lost").sum()),
                        "won": int((x["outcome"] == "won").sum()),
                        "tied": int((x["outcome"] == "tied").sum()),
                        "mean_diff_pp": x["diff"].mean(),
                        "custh_lost_share": (
                            x.loc[x["custh"] > 0, "custh"].sum() / x["custh"].abs().sum()
                            if x["custh"].abs().sum() > 0
                            else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- hypotheses
def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def hypothesis_table(F: pd.DataFrame, reg: pd.DataFrame, cfg: ReportCfg) -> pd.DataFrame:
    """Spearman of the regret difference with each hypothesis's feature at every budget share
    and both restoration inputs (headline elasticity). Headline rows: one-sided p in the
    declared direction and the Holm adjustment over all hypotheses."""
    from scipy.stats import spearmanr

    dcfg, h, fc = load_decision(), cfg.headline, cfg.failure
    rows = []
    for hy in fc.hypotheses:
        for r in (dcfg.restoration_model, dcfg.restoration_sensitivity):
            for B in dcfg.budget_shares:
                d = regret_diff(reg, hy.model, hy.reference, h.elasticity, B, r)
                x = pd.concat([F[hy.feature], d["diff"]], axis=1, join="inner").dropna()
                alt = "greater" if hy.direction == "positive" else "less"
                res = spearmanr(x.iloc[:, 0], x.iloc[:, 1], alternative=alt)
                headline = B == h.budget and r == h.restoration
                rows.append(
                    {
                        "id": hy.id,
                        "model": hy.model,
                        "reference": hy.reference,
                        "feature": hy.feature,
                        "direction": hy.direction,
                        "restoration": r,
                        "budget": B,
                        "headline": headline,
                        "n_storms": len(x),
                        "rho": float(res.statistic),
                        "p_one_sided": float(res.pvalue),
                    }
                )
    t = pd.DataFrame(rows)
    hl = t["headline"]
    t["p_holm"] = np.nan
    t.loc[hl, "p_holm"] = holm(t.loc[hl, "p_one_sided"])
    t["holds"] = pd.Series(pd.NA, index=t.index, dtype="boolean")
    t.loc[hl, "holds"] = (t.loc[hl, "p_holm"] < fc.alpha).to_numpy()
    return t


def run_block(block: str) -> dict[str, pd.DataFrame]:
    cfg = load_report()
    t = read_block(block)
    rows = county_rows(block, t["regret"]["storm_id"].unique())
    storms = t["regret"].groupby("storm_id")[["n_counties", "storm_type", "total_out"]].first()
    F = storm_features(rows, storms.reset_index(), cfg)
    return {
        "features": F.reset_index(),
        "describe": describe(F, t["regret"], cfg),
        "hypotheses": hypothesis_table(F, t["regret"], cfg),
        "hash": t["hash"],
    }


def write(out: dict, block: str) -> None:
    for k in TABLES:
        out[k].assign(config_hash=out["hash"]).to_parquet(
            paths.METRICS_DIR / f"failure_{k}_{block}.parquet", index=False, compression="zstd"
        )


def read(block: str) -> dict[str, pd.DataFrame]:
    return {
        k: pd.read_parquet(paths.METRICS_DIR / f"failure_{k}_{block}.parquet").drop(
            columns="config_hash"
        )
        for k in TABLES
    }


def report(out: dict, year: str, fc: FailureCfg | None = None) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    fc = fc or load_report().failure
    d = out["describe"]
    print(f"\n{year}: storms the model lost / won / tied vs the reference (headline setting)")
    print(
        d[d["by"] == "all"][
            ["model", "reference", "n_storms", "lost", "won", "tied", "custh_lost_share"]
        ]
        .round(2)
        .to_string(index=False)
    )
    d = d.assign(
        vs=d["model"].str.split("|").str[1].str[:3] + " vs " + d["reference"].str.split("|").str[0]
    )
    for by in ("family", "season", "state", "size_group"):
        x = d[d["by"] == by]
        piv = x.pivot_table(
            index="group", columns="vs", values=["lost", "mean_diff_pp"], aggfunc="first"
        )
        n = x.groupby("group")["n_storms"].first().rename(("", "storms"))
        print(f"\nby {by} (losses; mean gap in points of regret %):")
        print(pd.concat([n, piv.round(2)], axis=1).to_string())
    h = out["hypotheses"]
    print(f"\n{year}: declared hypotheses, rho of (model - reference) regret % with the feature")
    wide = h.pivot_table(
        index=["id", "feature", "direction", "restoration"], columns="budget", values="rho"
    )
    print(wide.round(3).to_string())
    hl = h[h["headline"]]
    print("\nheadline setting (one-sided test, Holm over the hypotheses):")
    print(
        hl[
            [
                "id",
                "model",
                "reference",
                "feature",
                "direction",
                "n_storms",
                "rho",
                "p_one_sided",
                "p_holm",
                "holds",
            ]
        ].to_string(index=False)
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.parse_args(argv)
    out = run_block("val")
    write(out, "val")
    report(out, BLOCKS["val"])
    print(f"\nwrote failure_{{{','.join(TABLES)}}}_val.parquet")


if __name__ == "__main__":
    main()
