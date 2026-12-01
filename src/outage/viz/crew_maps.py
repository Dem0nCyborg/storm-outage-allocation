"""Crew maps (Phase 7): where each plan put the mutual-aid crews in one storm.

For illustration only. The storms are chosen by the rule in ``config/report.yaml``
(``crew_maps``), fixed before 2024 was looked at: per year, the storm where the distributional
plan lost most to LightGBM's point forecast in customer-hours (pre-positioned, headline
setting), and the one where it won most.

Panels: the actual peak outage; then the crews placed in each county, as a share of the storm's
mutual-aid budget, by the hindsight plan, the point-forecast plan, the distributional plan
(every crew placed before the storm) and the distributional plan when crews may be held back
(the share it holds in reserve is written under it). Under each plan: its regret.

The plans are recomputed with the Phase 6 code and inputs (``decision.inputs.load_block``, so
the models must be on this machine) and checked against the stored Phase 6 regret.

Run ``python -m outage.viz.crew_maps`` (``make crew-maps``); writes
results/figures/eval/crew_map_{year}_{lost,won}_{storm_id}.png.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.config import load_decision, load_report
from outage.viz import style

CREW_EDGES = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0])
CREW_LABELS = ["0", "0.5%", "1%", "2%", "5%", "10%", "20%", "40%", "100%"]
# one-hue sequential ramp, light -> dark (a hue no policy uses as its identity colour)
CREW_COLORS = [
    "#efedf7",
    "#dcd7ef",
    "#c2b9e4",
    "#a597d6",
    "#8a74c8",
    "#6e52b5",
    "#55389b",
    "#3b2273",
]


def pick_storms(reg: pd.DataFrame) -> dict[str, str]:
    """{'lost': storm_id, 'won': storm_id} by the customer-hour gap, headline setting."""
    from outage.evaluation.failure import regret_diff

    cfg = load_report()
    h, c = cfg.headline, cfg.crew_maps
    d = regret_diff(
        reg,
        f"{c.model}|prepositioned",
        f"{c.reference}|prepositioned",
        h.elasticity,
        h.budget,
        h.restoration,
    )["diff_custh"]
    return {"lost": str(d.idxmax()), "won": str(d.idxmin())}


def storm_plans(st, consts: dict) -> dict:
    """Crews placed per county (x), reserve and realized damage of each plan, headline setting."""
    from outage.decision import optimizer as opt
    from outage.decision.damage import DamageParams, coefficients, local_crews
    from outage.decision.inputs import hours_at
    from outage.decision.oracle import oracle_allocation

    dcfg, rep = load_decision(), load_report()
    h, c = rep.headline, rep.crew_maps
    e, g = h.elasticity, dcfg.restoration_peak_grid
    p = DamageParams(e, consts["customers_per_crew"], consts["local_capacity"])
    L = local_crews(st.customers, p)
    B = h.budget * float(st.median_peak @ st.customers) / p.customers_per_crew

    def A(X):
        return coefficients(X, st.customers, hours_at(st.curves[h.restoration], X, g), p)

    A_true = A(st.true_peak)
    plans = {
        "oracle": (oracle_allocation(A_true, L, B, e), 0.0),
        c.reference: (opt.allocate(A(st.peaks[c.reference]), L, B, e), 0.0),
        c.model: (opt.allocate(A(st.peaks[c.model]), L, B, e), 0.0),
    }
    rec = opt.allocate_recourse(A(st.peaks[c.model]), L, B, e, dcfg.recourse_value)
    plans[f"{c.model}|recourse"] = (rec.x, rec.reserve)
    out = {"budget": B}
    for k, (x, z) in plans.items():
        dmg = opt.realized_damage(x, z, A_true, L, e, dcfg.recourse_value)
        out[k] = {"x": np.asarray(x, float), "reserve": float(z), "damage": dmg}
    d_or = out["oracle"]["damage"]
    for k in plans:
        out[k]["regret_pct"] = 100 * max(out[k]["damage"] - d_or, 0.0) / d_or
    return out


def figure(st, plans: dict, geo, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    style.apply_style()
    c = load_report().crew_maps
    geo = geo.sort_values("fips").reset_index(drop=True)
    paths_ = [style.geom_to_path(g) for g in geo.geometry]
    states = geo.dissolve(by="STATEFP").boundary
    in_storm = geo["fips"].isin(st.fips).to_numpy()
    sub = geo[in_storm]
    x0, y0, x1, y1 = sub.total_bounds
    pad = 0.15 * max(x1 - x0, y1 - y0, 4e4)
    cmap, norm = ListedColormap(CREW_COLORS), BoundaryNorm(CREW_EDGES, len(CREW_COLORS))
    B = plans["budget"]
    panels = [
        ("Actual peak outage", None),
        ("Hindsight plan", "oracle"),
        ("LightGBM point forecast", c.reference),
        ("Distribution, all placed before", c.model),
        ("Distribution, may hold crews back", f"{c.model}|recourse"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 5.2), dpi=120)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.8, bottom=0.2, wspace=0.04)
    for ax, (ttl, key) in zip(axes, panels, strict=True):
        if key is None:
            v = geo["fips"].map(pd.Series(st.true_peak, index=st.fips)).to_numpy(float)
            face = style.frac_colors(v)
        else:
            share = plans[key]["x"] / B if B > 0 else plans[key]["x"] * 0
            v = geo["fips"].map(pd.Series(share, index=st.fips)).to_numpy(float)
            face = cmap(norm(np.clip(np.nan_to_num(v), 0, 1)))
        face[~in_storm] = matplotlib.colors.to_rgba(style.NOT_IN_STORM)
        ax.add_collection(style.county_collection(paths_, facecolor=face, zorder=1))
        states.plot(ax=ax, color=style.STATE_EDGE, linewidth=0.8, zorder=3)
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(ttl, fontsize=10, loc="center")  # left-aligned titles overflow narrow maps
        if key is None:
            note = f"{float(st.true_peak @ st.customers):,.0f} customers out (sum of peaks)"
        else:
            note = f"regret {plans[key]['regret_pct']:.1f}% of the hindsight plan"
            if plans[key]["reserve"] > 0:
                note += f"\nheld back: {100 * plans[key]['reserve'] / B:.0f}% of the crews"
        ax.text(
            0.5,
            -0.03,
            note,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            color=style.INK_2,
        )
    cax = fig.add_axes([0.04, 0.08, 0.16, 0.025])
    style.frac_legend(fig, cax=cax, label="Peak customers out (share of county)")
    cax2 = fig.add_axes([0.4, 0.08, 0.4, 0.025])
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=cax2, orientation="horizontal", spacing="uniform", ticks=CREW_EDGES)
    cb.ax.set_xticklabels(CREW_LABELS)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, colors=style.INK_2)
    cb.set_label(
        "Mutual-aid crews placed in the county (share of the storm's budget)",
        color=style.INK_2,
        fontsize=9,
    )
    fig.suptitle(title, x=0.01, y=0.97, ha="left", fontsize=13, fontweight="bold")
    h = load_report().headline
    fig.text(
        0.01,
        0.89,
        f"{st.n} counties · {st.storm_type} · budget {B:,.1f} crews "
        f"({h.budget:g}× the need at the forecast median) · elasticity {h.elasticity:g} · "
        f"{h.restoration}",
        color=style.INK_2,
        fontsize=9,
    )
    return fig


def run_block(block: str, log=print) -> list:
    import matplotlib.pyplot as plt

    from outage.decision.inputs import load_block
    from outage.evaluation.full_eval import BLOCKS, read_block
    from outage.viz.animate import load_geometry

    t = read_block(block)
    reg = t["regret"]
    picks = pick_storms(reg)
    storms, consts = load_block(block, log=log)
    by_id = {s.storm_id: s for s in storms}
    geo = load_geometry()
    h, c = load_report().headline, load_report().crew_maps
    out_dir = paths.FIGURES_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for kind, sid in picks.items():
        st = by_id[sid]
        plans = storm_plans(st, consts)
        x = reg[
            (reg["run"] == "main")
            & (reg["elasticity"] == h.elasticity)
            & (reg["budget"] == h.budget)
            & (reg["restoration"] == h.restoration)
            & (reg["storm_id"] == sid)
        ]
        for key, pol, mode in (
            (c.model, c.model, "prepositioned"),
            (c.reference, c.reference, "prepositioned"),
            (f"{c.model}|recourse", c.model, "recourse"),
        ):
            stored = x[(x["policy"] == pol) & (x["mode"] == mode)]["regret_pct"].iloc[0]
            if not np.isclose(plans[key]["regret_pct"], stored, rtol=1e-6, atol=1e-6):
                raise RuntimeError(
                    f"{sid} {key}: regret {plans[key]['regret_pct']:.6f} vs " f"stored {stored:.6f}"
                )
        verb = "lost most" if kind == "lost" else "won most"
        title = (
            f"{BLOCKS[block]}, storm {sid}: where the distributional plan {verb} against "
            "the point forecast"
        )
        fig = figure(st, plans, geo, title)
        path = out_dir / f"crew_map_{BLOCKS[block]}_{kind}_{sid}.png"
        fig.savefig(path)
        plt.close(fig)
        log(f"  -> {path.relative_to(paths.ROOT)} (regret matches Phase 6)")
        written.append(path)
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--blocks", nargs="+", default=["val", "test"], choices=["val", "test"])
    a = ap.parse_args(argv)
    for b in a.blocks:
        run_block(b)


if __name__ == "__main__":
    main()
