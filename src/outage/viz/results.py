"""Phase 7 figures: the money chart, crews in fixed counts, elasticity, storm families, the
copula ablation and the 2023 vs 2024 verdicts.

Reads only results files (``eval_*`` from :mod:`outage.evaluation.full_eval`, the Phase 4 and
6 summaries) and writes PNGs to results/figures/eval/. Colors follow the policy in every
figure: the distributional plan blue, LightGBM's point forecast orange, the no-forecast
"wait and see" rule aqua (the first three slots of the validated categorical palette, which
pass the all-pairs colour-vision check); reference policies are greys told apart by marker and
label. Bands and whiskers are 95% storm-bootstrap intervals.

Run ``python -m outage.viz.results`` (part of ``make results``).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.config import load_decision, load_report
from outage.viz import style

OUT_DIR = paths.FIGURES_DIR / "eval"
YEAR = {"val": "2023", "test": "2024"}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY_DARK, GREY_MID, GREY_LIGHT = "#52514e", "#8f8e88", "#b4b3ae"

# label, color, marker
POLICY = {
    "population": ("Population share", GREY_LIGHT, "X"),
    "point_median": ("Forecast median (number)", GREY_DARK, "D"),
    "point_lgbm": ("LightGBM point forecast", ORANGE, "s"),
    "dist_independent": ("Distribution, counties independent", GREY_MID, "P"),
    "dist_copula": ("Distribution with copula", BLUE, "o"),
    "dist_exact": ("Distribution, exact average", GREY_MID, "v"),
    "wait_and_see": ("Wait and see (no forecast)", AQUA, "^"),
}
REF_LABEL = {
    "point_lgbm": "vs LightGBM point",
    "point_median": "vs forecast median",
    "wait_and_see": "vs wait and see",
    "dist_independent": "vs independent counties",
}
MODE_TITLE = {
    "prepositioned": "Every crew placed before the storm",
    "recourse": "Crews may be held back (worth ½ when sent late)",
}
LEVEL_POLICIES = {
    "prepositioned": ["population", "point_median", "dist_exact", "point_lgbm", "dist_copula"],
    "recourse": ["point_lgbm", "wait_and_see", "dist_copula"],
}
GAP_REFS = {
    "prepositioned": ["point_median", "point_lgbm"],
    "recourse": ["point_lgbm", "wait_and_see"],
}
REGRET_LABEL = "Excess customer-hours\n(% above the hindsight plan)"
SHARE_LABEL = "Mutual-aid crews (share of the storm's need at the forecast median)"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply_style()
    plt.rcParams.update({"axes.grid": True, "grid.color": style.GRID_LINE, "grid.linewidth": 0.6})
    return plt


def _read(name: str, block: str) -> pd.DataFrame:
    return pd.read_parquet(paths.METRICS_DIR / f"{name}_{block}.parquet")


def _sel(df: pd.DataFrame, **kw) -> pd.DataFrame:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def _share_axis(ax, budgets) -> None:
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b:g}×" for b in budgets])
    ax.minorticks_off()


def _line(ax, x, y, lo, hi, color, marker, label=None, lw=2.0, band=True, zorder=3):
    if band and lo is not None:
        ax.fill_between(x, lo, hi, color=color, alpha=0.11, linewidth=0, zorder=zorder - 1)
    ax.plot(
        x,
        y,
        color=color,
        lw=lw,
        marker=marker,
        ms=6,
        label=label,
        zorder=zorder,
        markeredgecolor=style.SURFACE,
        markeredgewidth=0.8,
    )


def _zero(ax) -> None:
    ax.axhline(0, color=style.INK_2, lw=0.8, zorder=1)


# ---------------------------------------------------------------------------- money chart
def money_chart(
    block: str,
    e: float | None = None,
    restoration: str | None = None,
    run: str = "main",
    budget_kind: str = "share",
):
    """Total regret vs budget (top) and the distributional plan's relative gap (bottom), both
    modes. ``budget_kind='fixed'`` is the roadmap's x axis (5-80 crews)."""
    plt = _plt()
    h = load_report().headline
    e = h.elasticity if e is None else e
    restoration = restoration or h.restoration
    lv, gp = _read("eval_levels", block), _read("eval_gaps", block)
    kw = {"run": run, "elasticity": e, "restoration": restoration, "budget_kind": budget_kind}
    lv, gp = _sel(lv, **kw), _sel(gp, **kw)
    d0 = load_decision().recourse_value
    lv, gp = _sel(lv, delta=d0, lambda_mult=1.0), _sel(gp, delta=d0, lambda_mult=1.0)
    budgets = sorted(lv["budget"].unique())

    fig, axes = plt.subplots(
        2, 2, figsize=(12.5, 8.6), dpi=130, sharex=True, gridspec_kw={"height_ratios": [1.35, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.1, hspace=0.12, wspace=0.16)
    for j, mode in enumerate(("prepositioned", "recourse")):
        ax = axes[0, j]
        for pol in LEVEL_POLICIES[mode]:
            x = lv[lv["name"] == f"{pol}|{mode}"].sort_values("budget")
            if x.empty:
                continue
            name, color, marker = POLICY[pol]
            hero = pol in ("dist_copula", "point_lgbm", "wait_and_see")
            _line(
                ax,
                x["budget"],
                x["total_regret_pct"],
                x["lo"],
                x["hi"],
                color,
                marker,
                label=name,
                lw=2.2 if hero else 1.4,
                band=hero,
                zorder=4 if hero else 3,
            )
        ax.set_title(MODE_TITLE[mode])
        ax.set_ylabel(REGRET_LABEL if j == 0 else "")
        ax.set_ylim(bottom=0)

        ax = axes[1, j]
        _zero(ax)
        for ref in GAP_REFS[mode]:
            g = gp[(gp["model"] == f"dist_copula|{mode}") & (gp["reference"] == f"{ref}|{mode}")]
            g = g.sort_values("budget")
            _, color, marker = POLICY[ref]
            _line(
                ax,
                g["budget"],
                g["rel_pct"],
                g["rel_lo"],
                g["rel_hi"],
                color,
                marker,
                label=REF_LABEL[ref],
                lw=1.8,
            )
        ax.set_ylabel("Distribution with copula:\nchange in regret (%)" if j == 0 else "")
        ax.legend(
            loc="center right" if mode == "recourse" else "lower left", frameon=False, fontsize=8.5
        )
        ax.set_xlabel(SHARE_LABEL if budget_kind == "share" else "Mutual-aid crews per storm")
        if budget_kind == "share":
            _share_axis(ax, budgets)
        else:
            ax.set_xscale("log")
            ax.set_xticks(budgets)
            ax.set_xticklabels([f"{b:g}" for b in budgets])
            ax.minorticks_off()
    ymax = max(a.get_ylim()[1] for a in axes[0])
    for a in axes[0]:
        a.set_ylim(0, ymax)
    lo_ = min(a.get_ylim()[0] for a in axes[1])
    hi_ = max(a.get_ylim()[1] for a in axes[1])
    for a in axes[1]:
        a.set_ylim(lo_, hi_)
    axes[1, 0].text(
        0.0,
        1.02,
        "below 0 = the distributional plan is better",
        transform=axes[1, 0].transAxes,
        fontsize=8,
        color=style.INK_2,
    )
    handles = {}
    for a in axes[0]:
        for hd, lb in zip(*a.get_legend_handles_labels(), strict=True):
            handles.setdefault(lb, hd)
    order = [
        POLICY[p][0]
        for p in (
            "population",
            "point_median",
            "point_lgbm",
            "dist_exact",
            "dist_copula",
            "wait_and_see",
        )
        if POLICY[p][0] in handles
    ]
    fig.legend(
        [handles[k] for k in order],
        order,
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.06, 0.915),
    )
    n = int(lv["n_storms"].iloc[0])
    what = "budget scaled to each storm" if budget_kind == "share" else "fixed crew counts"
    fig.suptitle(
        f"{YEAR[block]}: regret of each crew plan, {n} storms ({what}; elasticity {e:g}, "
        f"{restoration})",
        x=0.02,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.93,
        "Lower is better. Bands and the lower panels: 95% intervals over "
        "storms (storm bootstrap).",
        color=style.INK_2,
        fontsize=9,
    )
    return fig


# ---------------------------------------------------------------------------- elasticity
def elasticity_panel(block: str):
    """Relative gap of the distributional plan, per elasticity (columns) and restoration input
    (rows), against LightGBM and the median (pre-positioned) and against waiting (recourse)."""
    plt = _plt()
    cfg = load_decision()
    gp = _sel(_read("eval_gaps", block), run="main")
    budgets = cfg.budget_shares
    series = [
        ("prepositioned", "point_lgbm", "Placed before: vs LightGBM point"),
        ("prepositioned", "point_median", "Placed before: vs forecast median"),
        ("recourse", "wait_and_see", "Held back allowed: vs wait and see"),
    ]
    rest = [cfg.restoration_model, cfg.restoration_sensitivity]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), dpi=130, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.17, hspace=0.18, wspace=0.08)
    for i, r in enumerate(rest):
        for j, e in enumerate(cfg.elasticity_sweep):
            ax = axes[i, j]
            _zero(ax)
            x = _sel(gp, restoration=r, elasticity=e)
            for mode, ref, lab in series:
                g = x[(x["model"] == f"dist_copula|{mode}") & (x["reference"] == f"{ref}|{mode}")]
                g = g.sort_values("budget")
                _, color, marker = POLICY[ref]
                _line(
                    ax,
                    g["budget"],
                    g["rel_pct"],
                    g["rel_lo"],
                    g["rel_hi"],
                    color,
                    marker,
                    label=lab if (i, j) == (0, 0) else None,
                    lw=1.8,
                )
            _share_axis(ax, budgets)
            ax.set_title(f"elasticity {e:g} · restoration {r}", fontsize=10)
            if j == 0:
                ax.set_ylabel("Distribution with copula:\nchange in regret (%)")
            if i == 1:
                ax.set_xlabel("Mutual-aid crews (× storm's need)")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        f"{YEAR[block]}: does the conclusion depend on the assumed crew elasticity?",
        x=0.02,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.915,
        "Below 0 = the distributional plan has less regret. 95% intervals over " "storms.",
        color=style.INK_2,
        fontsize=9,
    )
    return fig


# ---------------------------------------------------------------------------- families
def family_chart(block: str):
    """Regret by storm family at the headline setting: levels (left), gaps (right)."""
    plt = _plt()
    cfg = load_report()
    h = cfg.headline
    f = _sel(
        _read("eval_families", block),
        run="main",
        elasticity=h.elasticity,
        budget=h.budget,
        restoration=h.restoration,
    )
    lv_all = _sel(
        _read("eval_levels", block),
        run="main",
        elasticity=h.elasticity,
        budget=h.budget,
        restoration=h.restoration,
    )
    fams = [g for g in cfg.storm_families if g in set(f["group"])]
    rows = ["all storms", *fams]
    shows = [
        ("population|prepositioned", "population"),
        ("point_lgbm|prepositioned", "point_lgbm"),
        ("dist_copula|prepositioned", "dist_copula"),
        ("wait_and_see|recourse", "wait_and_see"),
        ("dist_copula|recourse", "dist_copula"),
    ]
    gaps = [
        ("dist_copula|prepositioned", "point_lgbm|prepositioned", "Placed before: vs LightGBM"),
        ("dist_copula|recourse", "wait_and_see|recourse", "Held back allowed: vs waiting"),
    ]
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13, 5.6), dpi=130, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    fig.subplots_adjust(left=0.13, right=0.98, top=0.8, bottom=0.22, wspace=0.12)
    y0 = np.arange(len(rows))[::-1].astype(float)
    off = np.linspace(-0.28, 0.28, len(shows))
    lv = f[f["kind"] == "level"]
    for k, (name, pol) in enumerate(shows):
        label, color, marker = POLICY[pol]
        mode = name.split("|")[1]
        label = f"{label}{' (held back)' if mode == 'recourse' and pol == 'dist_copula' else ''}"
        hollow = mode == "recourse" and pol == "dist_copula"
        for i, g in enumerate(rows):
            x = (
                lv_all[lv_all["name"] == name]
                if g == "all storms"
                else lv[(lv["group"] == g) & (lv["name"] == name)]
            )
            if x.empty:
                continue
            x = x.iloc[0]
            shown = g == "all storms" or bool(x["shown"])
            c = color if shown else GREY_LIGHT
            if shown:
                a1.plot([x["lo"], x["hi"]], [y0[i] + off[k]] * 2, color=c, lw=1.6)
            a1.plot(
                x["total_regret_pct"],
                y0[i] + off[k],
                marker=marker,
                ms=7,
                ls="none",
                color=c,
                markerfacecolor=style.SURFACE if hollow else c,
                markeredgewidth=1.6,
                label=label if i == 0 else None,
            )
    counts = {g: int(lv[lv["group"] == g]["n_storms"].iloc[0]) for g in fams}
    counts["all storms"] = int(lv_all["n_storms"].iloc[0])
    tick = [
        f"{g}\n{counts[g]} storms"
        + ("" if g == "all storms" or counts[g] >= cfg.family_min_storms else " (too few)")
        for g in rows
    ]
    a1.set_yticks(y0)
    a1.set_yticklabels(tick)
    a1.set_xlabel(REGRET_LABEL.replace("\n", " "))
    a1.set_xlim(left=0)
    a1.grid(axis="y", visible=False)
    a1.set_title("Regret by storm family")

    gg = f[f["kind"] == "gap"]
    gall = _sel(
        _read("eval_gaps", block),
        run="main",
        elasticity=h.elasticity,
        budget=h.budget,
        restoration=h.restoration,
    )
    off2 = [-0.12, 0.12]
    _, color_l, _ = POLICY["point_lgbm"]
    for k, (m, r, lab) in enumerate(gaps):
        color = POLICY[r.split("|")[0]][1]
        marker = POLICY[r.split("|")[0]][2]
        for i, g in enumerate(rows):
            src = gall if g == "all storms" else gg[gg["group"] == g]
            x = src[(src["model"] == m) & (src["reference"] == r)]
            if x.empty:
                continue
            x = x.iloc[0]
            shown = g == "all storms" or bool(x["shown"])
            c = color if shown else GREY_LIGHT
            if shown:
                a2.plot([x["rel_lo"], x["rel_hi"]], [y0[i] + off2[k]] * 2, color=c, lw=1.6)
            a2.plot(
                x["rel_pct"],
                y0[i] + off2[k],
                marker=marker,
                ms=7,
                ls="none",
                color=c,
                label=lab if i == 0 else None,
            )
    a2.axvline(0, color=style.INK_2, lw=0.8)
    a2.set_yticks(y0)
    a2.set_yticklabels([])
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("Distribution with copula: change in regret (%)")
    a2.set_title("Gap (left of 0 = distribution better)")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(
        h1, l1, loc="lower left", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.02, 0.0)
    )
    fig.legend(
        h2, l2, loc="lower right", ncol=1, frameon=False, fontsize=8.5, bbox_to_anchor=(0.98, 0.0)
    )
    fig.suptitle(
        f"{YEAR[block]}: regret by storm family (elasticity {h.elasticity:g}, budget "
        f"{h.budget:g}× need, {h.restoration})",
        x=0.02,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.9,
        "95% intervals over the family's storms. Hollow = crews may be held "
        f"back. Families under {cfg.family_min_storms} storms in grey, no interval.",
        color=style.INK_2,
        fontsize=9,
    )
    return fig


# ---------------------------------------------------------------------------- copula
def copula_scores() -> pd.DataFrame:
    """Phase 4: the chosen copula vs independence, relative change in each whole-storm score
    with its interval, 2023 and 2024."""
    rows = []
    for block in ("val", "test"):
        b = _read("copula_bootstrap", block)
        b = b[(b["model"] == "exp_decay") & (b["reference"] == "independent")]
        if "tails" in b:  # 2023 also scored a mid-percentile variant; the declared one is random
            b = b[b["tails"] == "random"]
        for _, x in b.iterrows():
            ref = x["diff"] / (x["rel_pct"] / 100) if x["rel_pct"] else np.nan
            rows.append(
                {
                    "year": YEAR[block],
                    "metric": x["metric"],
                    "rel_pct": x["rel_pct"],
                    "rel_lo": 100 * x["lo"] / ref,
                    "rel_hi": 100 * x["hi"] / ref,
                    "verdict": x["verdict"],
                }
            )
    return pd.DataFrame(rows)


COPULA_METRICS = {
    "variogram": "Pattern (variogram)",
    "energy": "Whole storm (energy)",
    "total_crps": "Regional total (CRPS)",
    "variogram_top_decile": "Pattern, largest 10%",
    "energy_top_decile": "Whole storm, largest 10%",
    "total_crps_top_decile": "Regional total, largest 10%",
}


def copula_chart():
    plt = _plt()
    cfg = load_decision()
    sc = copula_scores()
    sc = sc[sc["metric"].isin(COPULA_METRICS)]
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13, 5.4), dpi=130, gridspec_kw={"width_ratios": [1, 1.2]}
    )
    fig.subplots_adjust(left=0.17, right=0.98, top=0.8, bottom=0.2, wspace=0.28)
    mets = [m for m in COPULA_METRICS if m in set(sc["metric"])]
    y0 = np.arange(len(mets))[::-1].astype(float)
    year_style = {"2023": ("none", -0.13), "2024": (None, 0.13)}
    for yr, (face, dy) in year_style.items():
        x = sc[sc["year"] == yr].set_index("metric").reindex(mets)
        for i, (_, r) in enumerate(x.iterrows()):
            a1.plot([r["rel_lo"], r["rel_hi"]], [y0[i] + dy] * 2, color=BLUE, lw=1.6)
            a1.plot(
                r["rel_pct"],
                y0[i] + dy,
                "o",
                ms=7,
                color=BLUE,
                markerfacecolor=style.SURFACE if face == "none" else BLUE,
                markeredgewidth=1.6,
                label=yr if i == 0 else None,
            )
    a1.axvline(0, color=style.INK_2, lw=0.8)
    a1.set_yticks(y0)
    a1.set_yticklabels([COPULA_METRICS[m] for m in mets])
    a1.grid(axis="y", visible=False)
    a1.set_xlabel("Copula vs independent counties: change in score (%)")
    a1.set_title("Forecast quality (Phase 4 scores)")
    a1.legend(frameon=False, fontsize=8.5, loc="lower right")

    _zero(a2)
    for block, face in (("val", "none"), ("test", None)):
        gp = _sel(
            _read("eval_gaps", block),
            run="main",
            elasticity=cfg.elasticity_main,
            restoration=cfg.restoration_model,
        )
        for mode, color, marker in (("prepositioned", GREY_DARK, "D"), ("recourse", BLUE, "o")):
            g = gp[
                (gp["model"] == f"dist_copula|{mode}")
                & (gp["reference"] == f"dist_independent|{mode}")
            ].sort_values("budget")
            what = "Placed before" if mode == "prepositioned" else "Held back allowed"
            lab = f"{what}, {YEAR[block]}"
            if face is None:  # 2024 only: four overlapping bands would hide the lines
                a2.fill_between(
                    g["budget"], g["rel_lo"], g["rel_hi"], color=color, alpha=0.09, linewidth=0
                )
            a2.plot(
                g["budget"],
                g["rel_pct"],
                color=color,
                lw=2.0 if face is None else 1.2,
                ls="-" if face is None else (0, (4, 2)),
                marker=marker,
                ms=6,
                markerfacecolor=style.SURFACE if face == "none" else color,
                label=lab,
            )
    _share_axis(a2, cfg.budget_shares)
    a2.set_xlabel("Mutual-aid crews (× storm's need)")
    a2.set_ylabel("Change in regret (%)")
    a2.set_title("Crew decisions (Phase 6 regret)")
    a2.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(
        "Does modelling which counties are hit together help?",
        x=0.02,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.9,
        "Copula (distance decay) vs counties treated as independent; below 0 = "
        "copula better. Hollow / dashed = 2023, solid = 2024. 95% intervals over storms "
        "(right: 2024 only).",
        color=style.INK_2,
        fontsize=9,
    )
    return fig


# ---------------------------------------------------------------------------- verdicts
def verdict_chart():
    plt = _plt()
    s = pd.read_parquet(paths.METRICS_DIR / "decision_final_summary_test.parquet")
    fig, ax = plt.subplots(figsize=(7.6, 7), dpi=130)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.84, bottom=0.12)
    lim = (
        min(s["rel_pct_2023"].min(), s["rel_pct_2024"].min()) - 5,
        max(s["rel_pct_2023"].max(), s["rel_pct_2024"].max()) + 5,
    )
    ax.fill_between([lim[0], 0], 0, lim[1], color=ORANGE, alpha=0.06, lw=0)
    ax.fill_between([0, lim[1]], lim[0], 0, color=ORANGE, alpha=0.06, lw=0)
    ax.plot(lim, lim, color=style.INK_2, lw=0.8)
    _zero(ax)
    ax.axvline(0, color=style.INK_2, lw=0.8)
    groups = [
        ("no clear difference", GREY_LIGHT, "o", "No clear difference in 2024"),
        ("model better", BLUE, "o", "First policy clearly better in 2024"),
        ("reference better", ORANGE, "s", "Second policy clearly better in 2024"),
    ]
    for v, color, marker, lab in groups:
        x = s[s["verdict_2024"] == v]
        ax.scatter(
            x["rel_pct_2023"],
            x["rel_pct_2024"],
            s=14,
            color=color,
            marker=marker,
            alpha=0.75,
            linewidths=0,
            label=f"{lab} ({len(x)})",
        )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("2023: change in regret, first vs second policy (%)")
    ax.set_ylabel("2024: change in regret (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    nrev = int(s["reversed"].sum())
    ax.text(
        0.98,
        0.03,
        f"Shaded: the sign flipped between years.\nClear verdicts reversed: {nrev}",
        transform=ax.transAxes,
        ha="right",
        fontsize=8.5,
        color=style.INK_2,
    )
    fig.suptitle(
        f"Phase 6 comparisons, 2023 vs 2024 ({len(s):,})",
        x=0.02,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.91,
        "Each dot: one comparison in one setting. On the diagonal = same gap " "both years.",
        color=style.INK_2,
        fontsize=9,
    )
    return fig


# ---------------------------------------------------------------------------- run
def figures(blocks=("val", "test")) -> dict:
    out = {}
    for b in blocks:
        out[f"money_chart_{b}"] = lambda b=b: money_chart(b)
        out[f"money_chart_fixed_{b}"] = lambda b=b: money_chart(b, run="fixed", budget_kind="fixed")
        out[f"elasticity_{b}"] = lambda b=b: elasticity_panel(b)
        out[f"storm_families_{b}"] = lambda b=b: family_chart(b)
    if set(blocks) == {"val", "test"}:
        out["copula_ablation"] = copula_chart
        out["verdicts_2023_vs_2024"] = verdict_chart
    return out


def main(argv=None) -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--blocks", nargs="+", default=["val", "test"], choices=["val", "test"])
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, make in figures(tuple(a.blocks)).items():
        fig = make()
        path = OUT_DIR / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"  -> {path.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
