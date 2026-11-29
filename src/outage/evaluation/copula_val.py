"""Phase 4 on 2023: whole-storm scenarios from each correlation structure, scored, and the choice.

The 2023 forecasts are the declared model's validation forecasts (``lgbmq_full_log_qavg_cp`` in
``quantile_ensemble_predictions_val.parquet``: trained on 2019-2022, conformal shifts from
2019-2022), joined by each structure fitted on 2019-2022 (``make copula``). For every storm
that hits two or more counties, 1,000 scenarios per structure (the same normal draws for every
structure) are scored with the variogram score (the choice metric), the energy score and the
CRPS of the regional total (``evaluation/multivariate.py``).

**Choice (tie rule, fixed before scoring):** structures are listed in order of simplicity;
the chosen one is the simplest that no more complex structure beats clearly on the variogram
score (paired storm bootstrap, 95% interval of the difference below zero). The same choice is
repeated for the midpoint-PIT fit as a sensitivity check.

Also checked: each county's CRPS from the scenarios equals its CRPS from the quantiles (the
copula must not change the marginals), and tail co-occurrence by distance (how often both
counties of a pair exceed their own 90% quantile, observed vs. scenarios).

Run: ``python -m outage.evaluation.copula_val`` (part of ``make copula``). Writes to
results/metrics/: copula_scores_val.parquet (per storm and structure), copula_bootstrap_val.parquet,
copula_tail_val.parquet, copula_choice_val.parquet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage import paths
from outage.evaluation import multivariate as mv
from outage.evaluation.crps import crps_quantiles, crps_samples
from outage.models import copula as cop

VAL_FILE = paths.METRICS_DIR / "quantile_ensemble_predictions_val.parquet"
METRICS = ("variogram", "energy", "total_crps")


def score_storms(df: pd.DataFrame, R: dict[str, np.ndarray], fips_order, D, customers, cfg,
                 taus, structures) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Per storm and structure: the three scores, the mean county CRPS from the scenarios, and
    pair exceedances aggregated by distance bin. Storms with one county are skipped (every
    structure gives them the same forecast)."""
    qc = cop.qcols(cfg.marginal, taus)
    sel, sc = cfg.selection, cfg.scenarios
    y_all, cust = df["peak_frac"].to_numpy(float), np.asarray(customers, float)
    t_col = taus.index(sel.tail_level)
    edges = np.asarray(cfg.fit.distance_bins_km, float)
    pos = {f: i for i, f in enumerate(fips_order)}
    multi = df.groupby("storm_id")["fips"].transform("size") >= 2
    df = df[multi].reset_index(drop=True)
    y_all, cust = y_all[multi.to_numpy()], cust[multi.to_numpy()]
    Q_all, f_all = df[qc].to_numpy(float), df["fips"].to_numpy()
    rows, pairs = [], []
    for kind in structures:
        for sid, r, X in cop.storm_scenarios(df, qc, taus, R[kind], fips_order, sc.n, sc.seed):
            y, w, Q = y_all[r], cust[r], Q_all[r]
            rows.append({
                "storm_id": sid, "structure": kind, "n_counties": len(r),
                "total_out": float(y @ w),
                "variogram": mv.variogram_score(X, y, sel.variogram_p),
                "energy": mv.energy_score(X, y),
                "total_crps": mv.total_crps(X, y, w),
                "county_crps_samples": float(np.mean([crps_samples(X[:, i], y[i])
                                                      for i in range(len(r))])),
                "county_crps_quantiles": float(crps_quantiles(y, Q, taus).mean()),
            })  # fmt: skip
            a, b, o, p = mv.pair_exceedance(X, y, Q[:, t_col])
            ii = np.array([pos[f] for f in f_all[r]])
            pairs.append(pd.DataFrame({"structure": kind, "d_km": D[ii[a], ii[b]], "n": len(r),
                                       "observed": o, "predicted": p}))  # fmt: skip
    return pd.DataFrame(rows), tail_table(pd.concat(pairs, ignore_index=True), edges)


def tail_table(pairs: pd.DataFrame, edges) -> pd.DataFrame:
    """Share of pairs with both counties above their threshold, observed vs the scenarios', by
    distance bin and by storm size (number of counties), plus all pairs."""
    d_lab = [f"{a:.0f}-{b:.0f} km" for a, b in zip(edges, edges[1:], strict=False)]
    pairs = pairs.assign(
        distance=pd.cut(pairs["d_km"], edges, labels=d_lab, right=False),
        size=pd.cut(pairs["n"], cop.SIZE_BINS, labels=cop.size_labels(), right=False),
    )
    out = []
    for group in ("distance", "size"):
        g = pairs.groupby(["structure", group], observed=True, sort=True)
        t = g.agg(n_pairs=("observed", "size"), observed_rate=("observed", "mean"),
                  predicted_rate=("predicted", "mean")).reset_index()  # fmt: skip
        out.append(t.rename(columns={group: "bin"}).assign(group=group))
    g = pairs.groupby("structure", sort=False)
    t = g.agg(n_pairs=("observed", "size"), observed_rate=("observed", "mean"),
              predicted_rate=("predicted", "mean")).reset_index()  # fmt: skip
    out.append(t.assign(bin="all", group="all"))
    t = pd.concat(out, ignore_index=True)
    t["bin"] = t["bin"].astype(str)
    return t[["group", "bin", "structure", "n_pairs", "observed_rate", "predicted_rate"]]


def ordered_pairs(structures) -> list[tuple[str, str]]:
    """Every (more complex, simpler) pair, for the tie rule; the first element is 'model'."""
    s = list(structures)
    return [(s[j], s[i]) for i in range(len(s)) for j in range(i + 1, len(s))]


def bootstrap_scores(scores: pd.DataFrame, structures, bcfg) -> pd.DataFrame:
    """Paired storm bootstrap of every (complex, simpler) pair on each score. One row per storm,
    so the `_top_decile` metric is the 10% of storms with the most customers out."""
    from outage.evaluation.bootstrap import bootstrap_losses

    wide = scores.pivot(index="storm_id", columns="structure")
    total = wide["total_out"][structures[0]].to_numpy()
    out = []
    for m in METRICS:
        losses = {k: wide[m][k].to_numpy() for k in structures}
        _, d = bootstrap_losses(wide.index.to_numpy(), total, losses, ordered_pairs(structures),
                                name=m, n_resamples=bcfg.n_resamples, seed=bcfg.seed,
                                level=bcfg.level)  # fmt: skip
        out.append(d)
    return pd.concat(out, ignore_index=True)


def choose_structure(diffs: pd.DataFrame, structures, metric: str) -> str:
    """The simplest structure that no more complex structure beats clearly on `metric`."""
    d = diffs[diffs["metric"] == metric]
    s = list(structures)
    for i, cand in enumerate(s):
        beaten = d[(d["reference"] == cand) & d["model"].isin(s[i + 1 :])]
        if not (beaten["verdict"] == "model better").any():
            return cand
    return s[-1]


def load_val(cfg, qcfg) -> pd.DataFrame:
    val = pd.read_parquet(VAL_FILE)
    cop.check_hash(val, VAL_FILE.name)
    qc = cop.qcols(cfg.marginal, qcfg.quantiles)
    missing = [c for c in qc if c not in val.columns]
    if missing:
        raise KeyError(f"{VAL_FILE.name} lacks {missing[:3]}: rerun `make quantile`")
    return val[["storm_id", "fips", "issue_time", qcfg.target, *qc]].reset_index(drop=True)


def main() -> None:
    from outage.config import config_hash, load_copula, load_evaluation, load_lgbm_quantile

    cfg, qcfg, ecfg = load_copula(), load_lgbm_quantile(), load_evaluation()
    taus = list(qcfg.quantiles)
    h = config_hash(cfg, qcfg)
    val = load_val(cfg, qcfg)
    fips, D = cop.county_distances()
    ref = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    customers = val["fips"].map(ref).to_numpy(float)
    if np.isnan(customers).any():
        raise KeyError("validation counties without a customer count")

    scores, tails_tab, boot, choice = [], [], [], []
    other = "mid" if cfg.pit.tails == "random" else "random"
    for tails in (cfg.pit.tails, other):
        f_fips, R = cop.load_fit(cop.fit_dir() / f"fit_train_{tails}.npz", h)
        if f_fips != fips:
            raise RuntimeError("fitted county order differs from county_ref: rerun `make copula`")
        sc, tt = score_storms(val, R, fips, D, customers, cfg, taus, cfg.structures)
        b = bootstrap_scores(sc, cfg.structures, ecfg.bootstrap)
        chosen = choose_structure(b, cfg.structures, cfg.selection.primary)
        scores.append(sc.assign(tails=tails))
        tails_tab.append(tt.assign(tails=tails))
        boot.append(b.assign(tails=tails))
        choice.append({"tails": tails, "primary": cfg.selection.primary, "chosen": chosen,
                       "configured": tails == cfg.pit.tails})  # fmt: skip
        print(f"tails={tails}: chosen structure {chosen}", flush=True)
    scores, tails_tab = pd.concat(scores, ignore_index=True), pd.concat(
        tails_tab, ignore_index=True
    )
    boot, choice = pd.concat(boot, ignore_index=True), pd.DataFrame(choice)
    m = paths.METRICS_DIR
    for name, df in [("scores", scores), ("tail", tails_tab), ("bootstrap", boot),
                     ("choice", choice)]:  # fmt: skip
        df.assign(config_hash=h).to_parquet(m / f"copula_{name}_val.parquet", index=False)
    report(scores, tails_tab, boot, choice, cfg)


def report(scores, tails_tab, boot, choice, cfg) -> None:
    pd.set_option("display.width", 170)
    t = cfg.pit.tails
    sc = scores[scores["tails"] == t]
    n = sc["storm_id"].nunique()
    mean = sc.groupby("structure", sort=False)[[*METRICS, "county_crps_samples"]].mean()
    rel = 100 * (mean[list(METRICS)] / mean.loc["independent", list(METRICS)] - 1)
    print(f"\n2023, {n} storms with 2+ counties, {cfg.scenarios.n} scenarios each "
          f"(percent vs independence; negative = better):")  # fmt: skip
    print(rel.round(2).to_string())
    g = sc.groupby("structure")
    gap = (g["county_crps_samples"].mean() / g["county_crps_quantiles"].mean() - 1) * 100
    print("\nMean county CRPS from scenarios vs from quantiles (%; marginals unchanged -> ~0):")
    print(gap.round(2).to_string())
    b = boot[(boot["tails"] == t) & (boot["reference"] == "independent")]
    show = b[["model", "metric", "rel_pct", "model_better_pct", "verdict"]].copy()
    show["rel_pct"] = show["rel_pct"].round(2)
    print("\nEach structure vs independence (paired storm bootstrap):")
    print(show.to_string(index=False))
    c = boot[(boot["tails"] == t) & (boot["metric"] == cfg.selection.primary)
             & (boot["reference"] != "independent")]  # fmt: skip
    print(f"\nTie rule on {cfg.selection.primary} (more complex vs simpler):")
    print(c[["model", "reference", "rel_pct", "lo", "hi", "verdict"]].to_string(index=False))
    tt = tails_tab[tails_tab["tails"] == t]
    piv = tt.pivot_table(index=["group", "bin"], columns="structure", values="predicted_rate",
                         sort=False)[list(cfg.structures)]  # fmt: skip
    first = tt[tt["structure"] == cfg.structures[0]].set_index(["group", "bin"])
    piv.insert(0, "observed", first["observed_rate"])
    piv.insert(0, "n_pairs", first["n_pairs"])
    print(f"\nBoth counties above their own {cfg.selection.tail_level:.0%} quantile "
          "(share of pairs), by distance and by storm size (counties):")  # fmt: skip
    print(piv.round(4).to_string())
    print("\n" + choice.to_string(index=False))


if __name__ == "__main__":
    main()
