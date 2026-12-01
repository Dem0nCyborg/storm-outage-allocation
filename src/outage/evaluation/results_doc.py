"""docs/results.md: every results table of the project, generated from results/metrics/.

Each number in the file comes from a stored results file (Phases 2-7), so the document cannot
drift from the results. Captions say what a table shows; readings belong in docs/decisions.md.

Run ``python -m outage.evaluation.results_doc`` (part of ``make results``, after
``outage.evaluation.full_eval`` and ``outage.viz.results``).
"""

from __future__ import annotations

import pandas as pd

from outage import paths
from outage.config import load_decision, load_report
from outage.viz.results import POLICY

DOC = paths.ROOT / "docs" / "results.md"
M = paths.METRICS_DIR
FIG = "../results/figures"


def _r(name: str) -> pd.DataFrame:
    return pd.read_parquet(M / name)


def _exists(name: str) -> bool:
    return (M / name).exists()


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.to_numpy()) + " |")
    return "\n".join(out)


def ci(v, lo, hi, d=1) -> str:
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def pct(v, d=1, sign=True) -> str:
    return f"{v:+.{d}f}%" if sign else f"{v:.{d}f}%"


def pname(name: str, with_mode: bool = True) -> str:
    pol, _, mode = name.partition("|")
    label = POLICY[pol][0]
    if with_mode and mode == "recourse" and pol.startswith("dist"):
        label += ", crews held back"
    return label


def informative(a: str, b: str) -> bool:
    """False for comparisons that are identical by construction: a point or population plan
    never holds crews back, so its recourse rows repeat the pre-positioned ones."""
    (pa, ma), (pb, mb) = a.split("|"), b.split("|")
    fixed = ("population", "point_lgbm", "point_median")
    if pa in fixed and pb in fixed and "recourse" in (ma, mb):
        return False
    return not (pa == pb and pa in fixed)


def mode_label(a: str, b: str) -> str:
    ma, mb = a.split("|")[1], b.split("|")[1]
    if ma != mb:
        return "held back vs placed before"
    return "placed before" if ma == "prepositioned" else "held back allowed"


def rel_ci(v, lo, hi) -> str:
    return f"{v:+.1f}% [{lo:+.1f}, {hi:+.1f}]"


SHORT = {"model better": "better", "reference better": "worse", "no clear difference": "n.s."}


# ---------------------------------------------------------------------------- sections
def forecast_section() -> str:
    pv = pd.concat(
        [
            _r("lgbm_point_val.parquet").assign(
                model=lambda d: "lgbm_" + d["feature_set"] + "_" + d["transform"]
            ),
            _r("baselines_val.parquet"),
        ]
    )
    pt = _r("metrics_test.parquet")
    names = {
        "climatology_mean": "County history, mean",
        "climatology_median": "County history, median",
        "persistence": "Previous storm",
        "lgbm_full_raw": "LightGBM, raw target",
        "lgbm_full_log": "LightGBM, log target",
    }
    rows = []
    for k, lab in names.items():
        a, b = pv.set_index("model").loc[k], pt.set_index("model").loc[k]
        rows.append(
            {
                "model": lab,
                "MAE 2023": f"{100 * a['mae']:.2f}",
                "MAE 2024": f"{100 * b['mae']:.2f}",
                "RMSE 2023": f"{100 * a['rmse']:.2f}",
                "RMSE 2024": f"{100 * b['rmse']:.2f}",
                "top-decile MAE 2023": f"{100 * a['mae_top_decile']:.2f}",
                "top-decile MAE 2024": f"{100 * b['mae_top_decile']:.2f}",
            }
        )
    t1 = md(pd.DataFrame(rows))

    dv = pd.concat([_r("quantile_val.parquet"), _r("cnn_val.parquet")]).set_index("model")
    dt = _r("dist_test.parquet").set_index("model")
    dnames = {
        "lgbmq_full_log_qavg_cp": "**LightGBM quantile, 5 seeds + conformal (carried forward)**",
        "lgbmq_full_log_qavg": "LightGBM quantile, 5 seeds, uncorrected",
        "cnn_full_log_qavg_cp": "CNN on weather grids, 5 seeds + conformal",
        "mlp_full_log_qavg_cp": "Same network without grids + conformal",
        "climatology_dist": "County storm history",
    }
    rows = []
    for k, lab in dnames.items():
        a, b = dv.loc[k], dt.loc[k]
        rows.append(
            {
                "forecast": lab,
                "CRPS 2023": f"{100 * a['crps']:.3f}",
                "CRPS 2024": f"{100 * b['crps']:.3f}",
                "top decile 2023": f"{100 * a['crps_top_decile']:.2f}",
                "top decile 2024": f"{100 * b['crps_top_decile']:.2f}",
                "80% covers 2023": f"{100 * a['cover_80']:.1f}",
                "80% covers 2024": f"{100 * b['cover_80']:.1f}",
                "below q95 2024": f"{100 * b['below_q95']:.1f}",
                "cal. error 2024": f"{100 * b['calibration_error']:.2f}",
            }
        )
    for k, lab in (
        ("lgbm_full_log", "LightGBM point, log (CRPS = MAE)"),
        ("lgbm_full_raw", "LightGBM point, raw (CRPS = MAE)"),
    ):
        a, b = pv.set_index("model").loc[k], pt.set_index("model").loc[k]
        rows.append(
            {
                "forecast": lab,
                "CRPS 2023": f"{100 * a['mae']:.3f}",
                "CRPS 2024": f"{100 * b['mae']:.3f}",
            }
        )
    t2 = md(pd.DataFrame(rows))

    s = _r("dist_final_test_summary.parquet")
    keep = s[s["metric"].isin(["crps", "crps_top_decile"])]
    rows = [
        {
            "comparison": f"{x['model']} vs {x['reference']}",
            "score": x["metric"],
            "2023": f"{x['rel_pct_val']:+.1f}% {SHORT[x['verdict_val']]}",
            "2024": f"{x['rel_pct_test']:+.1f}% {SHORT[x['verdict_test']]}",
        }
        for _, x in keep.iterrows()
    ]
    t3 = md(pd.DataFrame(rows))
    return f"""## 1. Forecast quality (Phases 2-3)

Peak customers out as a share of each county's customers, in percentage points; 2023: 2,519
county-storm rows, 2024: 2,903. Models fitted on 2019-2022 for 2023 and on 2019-2023 for 2024.

**Table 1a. Point forecasts** (lower is better)

{t1}

**Table 1b. Distributional forecasts** (CRPS, lower is better; a point forecast's CRPS is its
absolute error; coverage of the central 80% interval and share below the 95% quantile, nominal
80 / 95; calibration error = mean absolute gap over the eight quantile levels)

{t2}

**Table 1c. Declared comparisons** (relative change in mean CRPS, storm bootstrap; "better" /
"worse" = the 95% interval excludes 0 for the first model, "n.s." = no clear difference)

{t3}

Calibration: ![calibration 2024]({FIG}/calibration_test.png)
"""


def copula_section() -> str:
    s = _r("copula_final_summary_test.parquet")
    s = s[(s["model"] == "exp_decay") & (s["reference"] == "independent")]
    names = {
        "variogram": "pattern (variogram)",
        "energy": "whole storm (energy)",
        "total_crps": "regional total (CRPS)",
    }
    rows = []
    for _, x in s.iterrows():
        base, _, top = x["metric"].partition("_top_decile")
        if base not in names:
            continue
        rows.append(
            {
                "score": names[base]
                + (", largest 10% of storms" if x["metric"].endswith("_top_decile") else ""),
                "2023": f"{x['rel_pct_2023']:+.1f}% " f"{SHORT[x['verdict_2023']]}",
                "2024": f"{x['rel_pct_2024']:+.1f}% " f"{SHORT[x['verdict_2024']]}",
            }
        )
    return f"""## 2. Joint scenarios (Phase 4)

Distance-decay Gaussian copula vs counties treated as independent, same marginals; relative
change in each whole-storm score (lower is better), storm bootstrap.

**Table 2.**

{md(pd.DataFrame(rows))}
"""


def restoration_section() -> str:
    v = _r("restoration_scores_val.parquet").set_index("model")
    t = _r("restoration_scores_test.parquet").set_index("model")
    names = {
        "median_all": "Overall median",
        "median_by_size": "Median by outage size",
        "weibull_aft": "Weibull AFT",
        "cox_ph": "**Cox PH (chosen)**",
        "lgbm_log": "LightGBM, log hours",
        "lgbm_hazard": "LightGBM discrete hazard",
    }
    rows = [
        {
            "model": lab,
            "MAE h 2023": f"{v.loc[k, 'mae']:.2f}",
            "MAE h 2024": f"{t.loc[k, 'mae']:.2f}",
            "C-index 2023": f"{v.loc[k, 'c_index']:.3f}",
            "C-index 2024": f"{t.loc[k, 'c_index']:.3f}",
            "customer-hours bias of the mean 2024": f"{t.loc[k, 'mean_bias_pct']:+.0f}%",
        }
        for k, lab in names.items()
    ]
    n23, n24 = int(v.loc["cox_ph", "n"]), int(t.loc["cox_ph", "n"])
    return f"""## 3. Restoration time (Phase 5)

Hours from the peak until 95% of it is restored, given the actual peak; 2023: {n23:,}
uncensored labels, 2024: {n24:,}.

**Table 3.**

{md(pd.DataFrame(rows))}
"""


ORDER = [
    "population|prepositioned",
    "point_median|prepositioned",
    "point_lgbm|prepositioned",
    "dist_independent|prepositioned",
    "dist_copula|prepositioned",
    "dist_exact|prepositioned",
    "wait_and_see|recourse",
    "dist_independent|recourse",
    "dist_copula|recourse",
]


def _levels(block: str, **kw) -> pd.DataFrame:
    x = _r(f"eval_levels_{block}.parquet")
    for k, v in kw.items():
        x = x[x[k] == v]
    return x


def _head(df: pd.DataFrame) -> pd.DataFrame:
    h = load_report().headline
    d0 = load_decision().recourse_value
    return df[
        (df["run"] == "main")
        & (df["elasticity"] == h.elasticity)
        & (df["restoration"] == h.restoration)
        & (df["delta"] == d0)
    ]


def regret_section() -> str:
    h = load_report().headline
    lv = {b: _head(_levels(b)) for b in ("val", "test")}
    rows = []
    for name in ORDER:
        r = {"policy": pname(name)}
        for b, yr in (("val", "2023"), ("test", "2024")):
            x = lv[b][(lv[b]["name"] == name) & (lv[b]["budget"] == h.budget)].iloc[0]
            r[yr] = ci(x["total_regret_pct"], x["lo"], x["hi"])
        rows.append(r)
    n23 = int(lv["val"]["n_storms"].iloc[0])
    n24 = int(lv["test"]["n_storms"].iloc[0])
    t4 = md(pd.DataFrame(rows))

    budgets = load_decision().budget_shares
    rows = []
    for name in ORDER:
        r = {"policy": pname(name)}
        for B in budgets:
            x = lv["test"][(lv["test"]["name"] == name) & (lv["test"]["budget"] == B)].iloc[0]
            r[f"{B:g}×"] = ci(x["total_regret_pct"], x["lo"], x["hi"])
        rows.append(r)
    t5 = md(pd.DataFrame(rows))

    pairs = [
        ("point_lgbm|prepositioned", "population|prepositioned"),
        ("dist_copula|prepositioned", "point_lgbm|prepositioned"),
        ("dist_copula|prepositioned", "point_median|prepositioned"),
        ("dist_exact|prepositioned", "point_median|prepositioned"),
        ("dist_exact|prepositioned", "point_lgbm|prepositioned"),
        ("dist_copula|prepositioned", "dist_independent|prepositioned"),
        ("dist_copula|recourse", "point_lgbm|recourse"),
        ("dist_copula|recourse", "wait_and_see|recourse"),
        ("dist_copula|recourse", "dist_independent|recourse"),
    ]
    gp = {b: _head(_r(f"eval_gaps_{b}.parquet")) for b in ("val", "test")}
    rows = []
    for a, ref in pairs:
        r = {"policy": pname(a), "vs": pname(ref)}
        for b, yr in (("val", "2023"), ("test", "2024")):
            g = gp[b]
            x = g[(g["model"] == a) & (g["reference"] == ref) & (g["budget"] == h.budget)]
            x = x.iloc[0]
            r[yr] = f"{rel_ci(x['rel_pct'], x['rel_lo'], x['rel_hi'])} {SHORT[x['verdict']]}"
            if not x["declared"]:
                r[yr] += " (not declared)"
        rows.append(r)
    t6 = md(pd.DataFrame(rows))

    rob = pd.merge(
        _r("decision_robustness_val.parquet"),
        _r("decision_robustness_test.parquet"),
        on=["model", "reference"],
        suffixes=("_2023", "_2024"),
    )
    rob = rob[[informative(a, b) for a, b in zip(rob["model"], rob["reference"], strict=True)]]
    rows = [
        {
            "mode": mode_label(x["model"], x["reference"]),
            "policy": pname(x["model"], False),
            "vs": pname(x["reference"], False),
            "2023 better / n.s. / worse": f"{x['model_better_2023']} / "
            f"{x['no_clear_difference_2023']} / {x['reference_better_2023']}",
            "2024 better / n.s. / worse": f"{x['model_better_2024']} / "
            f"{x['no_clear_difference_2024']} / {x['reference_better_2024']}",
            "range 2024": f"{x['rel_pct_min_2024']:+.1f}% to {x['rel_pct_max_2024']:+.1f}%",
        }
        for _, x in rob.iterrows()
    ]
    t7 = md(pd.DataFrame(rows))
    fs = _r("decision_final_summary_test.parquet")
    nrev, nch = int(fs["reversed"].sum()), int(fs["changed"].sum())
    return f"""## 4. Crew allocation: regret against the hindsight plan (Phase 6)

Regret = customer-hours lost under the policy's crews minus under the hindsight-optimal crews,
summed over the storms, as % of the hindsight plan's customer-hours (lower is better).
Headline setting: elasticity {h.elasticity:g}, mutual-aid budget {h.budget:g}× the storm's need at
the forecast median, restoration hours from {h.restoration}. Brackets: 95% storm-bootstrap
interval ({n23} storms in 2023, {n24} in 2024). "Crews held back": recourse mode, a crew sent
after the peaks are known is worth half a crew placed before the storm. Point and population
plans never hold crews back, so their two modes are the same.

**Table 4. Regret by policy, headline setting**

{t4}

**Figure 5 (the money chart), 2024:** ![money chart 2024]({FIG}/eval/money_chart_test.png)

Same for 2023: [money_chart_val.png]({FIG}/eval/money_chart_val.png). With fixed crew counts
(5-80 per storm, the roadmap's axis): [2024]({FIG}/eval/money_chart_fixed_test.png),
[2023]({FIG}/eval/money_chart_fixed_val.png).

**Table 5. Regret vs mutual-aid budget, 2024** (the money chart as a table)

{t5}

**Table 6. Key gaps, headline setting** (relative change in total regret, first policy vs the
second, with its 95% interval; "better" / "worse" = the interval of the difference excludes 0)

{t6}

**Table 7. How robust each verdict is** (main run: 30 settings = 3 elasticities × 5 budgets ×
2 restoration inputs; counts of settings where the first policy is clearly better / no clear
difference / clearly worse; "held back vs placed before" = the same policy with and without
recourse)

{t7}

Across all {len(fs):,} Phase 6 comparisons, {nch} verdicts changed between 2023 and 2024 and
{nrev} reversed: ![verdicts]({FIG}/eval/verdicts_2023_vs_2024.png)
"""


def family_section() -> str:
    cfg = load_report()
    h = cfg.headline
    names = [
        "population|prepositioned",
        "point_lgbm|prepositioned",
        "dist_copula|prepositioned",
        "wait_and_see|recourse",
        "dist_copula|recourse",
    ]
    out = []
    for b, yr in (("val", "2023"), ("test", "2024")):
        f = _head(_r(f"eval_families_{b}.parquet"))
        f = f[(f["budget"] == h.budget) & (f["kind"] == "level")]
        rows = []
        for g in cfg.storm_families:
            x = f[f["group"] == g]
            if x.empty:
                continue
            r = {"family": g, "storms": int(x["n_storms"].iloc[0])}
            for n in names:
                y = x[x["name"] == n].iloc[0]
                r[pname(n)] = (
                    ci(y["total_regret_pct"], y["lo"], y["hi"])
                    if y["shown"]
                    else f"{y['total_regret_pct']:.1f} (too few)"
                )
            rows.append(r)
        out.append(f"**{yr}**\n\n{md(pd.DataFrame(rows))}")
    fam = ", ".join(f"{k} = {' + '.join(v).lower()}" for k, v in cfg.storm_families.items())
    return f"""## 5. Regret by storm family

Storm types pooled by cause ({fam}); headline setting; intervals over the family's storms.
Families with fewer than {cfg.family_min_storms} storms get no interval.

**Table 8.**

{out[0]}

{out[1]}

![families 2024]({FIG}/eval/storm_families_test.png) · [2023]({FIG}/eval/storm_families_val.png)
"""


def sensitivity_section() -> str:
    return f"""## 6. Sensitivity and the copula ablation

Elasticity (0.4 / 0.6 / 0.8) and restoration input (`cox_ph` / `lgbm_log`), relative gap of the
distributional plan with its interval:

![elasticity 2024]({FIG}/eval/elasticity_test.png) · [2023]({FIG}/eval/elasticity_val.png)

Copula vs independent counties, as forecasts (Phase 4 scores) and as crew decisions (Phase 6
regret, both modes, both years):

![copula ablation]({FIG}/eval/copula_ablation.png)
"""


def failure_section() -> str:
    if not _exists("failure_hypotheses_val.parquet"):
        return ""
    blocks = [("val", "2023")] + (
        [("test", "2024")] if _exists("failure_hypotheses_test.parquet") else []
    )
    parts = []
    for b, yr in blocks:
        d = _r(f"failure_describe_{b}.parquet")
        d = d[d["by"] == "all"]
        rows = [
            {
                "policy": pname(x["model"]),
                "vs": pname(x["reference"]),
                "lost / won / tied": f"{x['lost']} / {x['won']} / {x['tied']}",
                "share of the customer-hour swings that are losses": (
                    f"{100 * x['custh_lost_share']:.0f}%"
                ),
            }
            for _, x in d.iterrows()
        ]
        parts.append(f"**{yr}** ({int(d['n_storms'].iloc[0])} storms)\n\n{md(pd.DataFrame(rows))}")
    hv = _r("failure_hypotheses_val.parquet")
    hv = hv[hv["headline"]].set_index("id")
    ht = None
    if _exists("failure_hypotheses_test.parquet"):
        ht = _r("failure_hypotheses_test.parquet")
        ht = ht[ht["headline"]].set_index("id")
    rows = []
    for i, x in hv.iterrows():
        r = {
            "id": i,
            "policy": pname(x["model"]),
            "vs": pname(x["reference"]),
            "feature": x["feature"],
            "expected sign": "+" if x["direction"] == "positive" else "-",
            "rho 2023": f"{x['rho']:+.2f}",
            "Holm p 2023": f"{x['p_holm']:.1g}",
        }
        if ht is not None:
            y = ht.loc[i]
            r |= {
                "rho 2024": f"{y['rho']:+.2f}",
                "Holm p 2024": f"{y['p_holm']:.2g}",
                "holds on 2024": "yes" if bool(y["holds"]) else "no",
            }
        rows.append(r)
    note = "" if ht is not None else "\n2024 test not run yet (`make final-failure`).\n"
    return f"""## 7. Failure analysis (Phase 7)

Storms where the distributional plan had more regret than the reference (headline setting;
"tied" = within 1e-9 points).

**Table 9.**

{chr(10).join(p + chr(10) for p in parts)}
**Table 10. Hypotheses declared from 2023 and tested once on 2024** (Spearman of the per-storm
regret difference, first policy minus second, with the storm feature; one-sided in the
expected direction, Holm over the five; features defined in `evaluation/failure.py`)

{md(pd.DataFrame(rows))}
{note}"""


def wilcoxon_section() -> str:
    rows = []
    for b, yr in (("val", "2023"), ("test", "2024")):
        if not _exists(f"eval_wilcoxon_{b}.parquet"):
            continue
        w = _r(f"eval_wilcoxon_{b}.parquet")
        cross = (w["wilcoxon_p_stored"] < 0.05) != (w["wilcoxon_p_tol"] < 0.05)
        rows.append(
            {
                "year": yr,
                "comparisons": len(w),
                "p-values that cross 0.05": int(cross.sum()),
                "of which recourse vs wait and see": int(
                    (cross & w["reference"].eq("wait_and_see|recourse")).sum()
                ),
            }
        )
    return f"""## Notes

Wilcoxon signed-rank p-values recomputed with per-storm differences under 1e-9 points counted
as ties (Phase 6 counted floating-point noise as differences); the verdicts above are the storm
bootstrap's and do not depend on it. Per comparison: `results/metrics/eval_wilcoxon_*.parquet`.

{md(pd.DataFrame(rows))}
"""


def build() -> str:
    head = """# Results

Generated by `make results` from `results/metrics/`; do not edit by hand. 2023 is the
validation year (every choice was made on it), 2024 the one-time test year, run once per phase
with every setting frozen. Methods and readings: `docs/decisions.md`.
"""
    parts = [
        head,
        forecast_section(),
        copula_section(),
        restoration_section(),
        regret_section(),
        family_section(),
        sensitivity_section(),
        failure_section(),
        wilcoxon_section(),
    ]
    return "\n".join(p for p in parts if p).rstrip() + "\n"


def main(argv=None) -> None:
    DOC.write_text(build())
    print(f"  -> {DOC.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
