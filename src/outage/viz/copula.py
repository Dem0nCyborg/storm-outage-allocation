"""Phase 4 figures: do copula scenarios look like storms, and how does the dependence behave?

* ``copula_scenarios_<storm>.png`` (the 3 largest 2023 storms): top row, the actual peak and
  three copula scenarios; bottom row, the forecast median and three independent scenarios. Column
  k of both rows uses the SAME standard normal draws (scenario k of the storm, not picked), so the
  only difference is the correlation: copula scenarios should show contiguous bad regions,
  independent ones a scattered pattern. Same fixed bins as every other map.
* ``copula_dependence.png``: (a) correlation of forecast surprises by distance on 2019-2022 with
  the fitted curves; (b) and (c) on 2023, the share of county pairs with both counties above
  their own 90% quantile, observed vs. the chosen copula vs. independence, by distance and by
  storm size.

Also writes ``results/metrics/copula_moran_val.parquet``: spatial clustering of the surprises
(Moran's I of the normal scores over adjacent counties) for every 2023 storm with 10+ counties,
observed vs. the mean over 100 scenarios of each structure. It turns "looks like a storm" into
a number: independent scenarios have I near 0, observed surprises are clustered.

Run: ``python -m outage.viz.copula`` (after ``make copula``; part of ``make copula``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage import paths
from outage.models import copula as cop
from outage.viz import style

COPULA_COLOR = "#257de0"  # categorical slot 1
INDEPENDENT_COLOR = "#f47230"  # categorical slot 2 (below 3:1 contrast: always direct-labelled)
N_STORMS, N_SHOWN, N_MORAN, MIN_COUNTIES = 3, 3, 100, 10
MORAN_FILE = "copula_moran_val.parquet"


# ---------------------------------------------------------------- spatial clustering
def adjacency_matrix(adj: pd.DataFrame, fips) -> np.ndarray:
    """Binary symmetric adjacency among `fips` (in that order) from (fips, neighbor_fips) pairs."""
    pos = {f: i for i, f in enumerate(fips)}
    W = np.zeros((len(pos), len(pos)))
    a = adj[adj["fips"].isin(pos) & adj["neighbor_fips"].isin(pos)]
    W[a["fips"].map(pos).to_numpy(), a["neighbor_fips"].map(pos).to_numpy()] = 1.0
    return np.maximum(W, W.T)


def morans_i(Z, W) -> np.ndarray:
    """Moran's I of each row of Z (m, n) over the adjacency W (n, n); nan without neighbours."""
    Z = np.atleast_2d(np.asarray(Z, float))
    s0 = W.sum()
    if s0 == 0:
        return np.full(len(Z), np.nan)
    Zc = Z - Z.mean(axis=1, keepdims=True)
    num = np.einsum("ij,jk,ik->i", Zc, W, Zc)
    den = (Zc**2).sum(axis=1)
    return Z.shape[1] / s0 * np.divide(num, den, out=np.full(len(Z), np.nan), where=den > 0)


def moran_table(
    val: pd.DataFrame, R: dict, fips_order, adj, taus, qc, clip, seed, structures
) -> pd.DataFrame:
    """Per 2023 storm with MIN_COUNTIES+ counties: Moran's I of the observed surprises (midpoint
    PIT normal scores) and the mean over N_MORAN scenarios of each structure (same draws)."""
    pos = {f: i for i, f in enumerate(fips_order)}
    rows = []
    for sid, r in val.groupby("storm_id", sort=True).indices.items():
        if len(r) < MIN_COUNTIES:
            continue
        r = r[np.argsort(val["fips"].to_numpy()[r], kind="stable")]
        f = val["fips"].to_numpy()[r]
        W = adjacency_matrix(adj, f)
        if W.sum() == 0:
            continue
        lo, hi = cop.pit_bounds(val["peak_frac"].to_numpy()[r], val[qc].to_numpy()[r], taus)
        z_obs = cop.normal_scores((lo + hi) / 2, clip)
        E = cop.normal_draws(sid, len(r), N_MORAN, seed)
        ii = np.array([pos[x] for x in f])
        row = {"storm_id": sid, "n_counties": len(r), "observed": float(morans_i(z_obs, W)[0])}
        for k in structures:
            Z = E @ np.linalg.cholesky(cop.as_corr(R[k]).sub(ii)).T
            row[k] = float(np.nanmean(morans_i(Z, W)))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- scenario maps
def scenario_figure(
    storm_id, rows: pd.DataFrame, X_cop, X_ind, median, geo, customers, title, note: str = ""
):
    """2 x (1 + N_SHOWN) maps of one storm (see module docstring). rows: the storm's rows in
    the order of the scenario columns."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    style.apply_style()
    geo = geo.sort_values("fips").reset_index(drop=True)
    in_storm = geo["fips"].isin(rows["fips"]).to_numpy()
    county_paths = [style.geom_to_path(g) for g in geo.geometry]
    states = geo.dissolve(by="STATEFP").boundary
    x0, y0, x1, y1 = geo[in_storm].total_bounds
    pad = 0.08 * max(x1 - x0, y1 - y0)
    cust = rows["fips"].map(customers).to_numpy(float)
    order = rows["fips"].to_numpy()

    k = 1 + N_SHOWN
    fig, axes = plt.subplots(2, k, figsize=(3.3 * k, 8.4), dpi=110)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.14, wspace=0.03, hspace=0.32)
    panels = [[("Actual peak", rows["peak_frac"].to_numpy())], [("Forecast median", median)]]
    for j in range(N_SHOWN):
        panels[0].append((f"Copula scenario {j + 1}", X_cop[j]))
        panels[1].append((f"Independent scenario {j + 1}", X_ind[j]))
    for r_, row_panels in enumerate(panels):
        for c_, (name, v) in enumerate(row_panels):
            ax = axes[r_, c_]
            vals = pd.Series(v, index=order)
            face = style.frac_colors(geo["fips"].map(vals).to_numpy(float))
            face[~in_storm] = matplotlib.colors.to_rgba(style.NOT_IN_STORM)
            ax.add_collection(style.county_collection(county_paths, facecolor=face, zorder=1))
            states.plot(ax=ax, color=style.STATE_EDGE, linewidth=0.7, zorder=3)
            ax.set_xlim(x0 - pad, x1 + pad)
            ax.set_ylim(y0 - pad, y1 + pad)
            ax.set_aspect("equal")
            ax.set_axis_off()
            ax.set_title(name, fontsize=10)
            ax.text(
                0.0,
                -0.01,
                f"{np.asarray(v) @ cust:,.0f} customers (sum of peaks)",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color=style.INK_2,
            )
    cax = fig.add_axes([0.2, 0.06, 0.45, 0.02])
    style.frac_legend(fig, cax=cax, label="Peak customers out (share of county customers)")
    fig.legend(
        handles=[Patch(facecolor=style.NOT_IN_STORM, edgecolor="none", label="Not in this storm")],
        loc="center left",
        bbox_to_anchor=(0.68, 0.07),
        frameon=False,
        fontsize=8,
        labelcolor=style.INK_2,
    )
    fig.suptitle(title, x=0.01, y=0.975, ha="left", fontsize=13, fontweight="bold")
    fig.text(
        0.01,
        0.915,
        "Each column uses the same random draws; only the correlation differs. "
        "Scenarios are the first three of 1,000, not picked." + (f"\n{note}" if note else ""),
        fontsize=9,
        color=style.INK_2,
        va="top",
    )
    return fig


# ---------------------------------------------------------------- dependence panels
def spread_labels(items, gap: float):
    """(y, label, color) items with y nudged apart so no two labels are closer than `gap`."""
    items = sorted(items, key=lambda t: t[0])
    out, prev = [], -np.inf
    for y, lab, col in items:
        y = max(y, prev + gap)
        out.append((y, lab, col))
        prev = y
    return out


def dependence_figure(
    curve: pd.DataFrame, params: pd.DataFrame, tail_val: pd.DataFrame, chosen: str, tails: str
):
    """Three panels: correlation vs distance (training), tail co-occurrence by distance and by
    storm size (2023)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.6), dpi=110, gridspec_kw={"width_ratios": [1.15, 1.15, 1]}
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.8, bottom=0.17, wspace=0.28)
    p = params[params["tails"] == tails].set_index("structure")

    # (a) correlation of surprises vs distance, training
    ax = axes[0]
    c = curve[(curve["tails"] == tails) & (curve["n_pairs"] >= 50)]
    size = 8 + 120 * np.sqrt(c["n_pairs"] / c["n_pairs"].max())
    ax.scatter(
        c["mean_d_km"],
        c["corr"],
        s=size,
        color=style.INK,
        zorder=3,
        edgecolor=style.SURFACE,
        linewidth=1.5,
    )
    d = np.linspace(1, 650, 300)
    fit = p.loc[chosen]
    ax.plot(d, fit["sill"] * np.exp(-d / fit["length_km"]), color=COPULA_COLOR, lw=2)
    ax.annotate(
        f"fitted: {fit['sill']:.2f} exp(-d / {fit['length_km']:.0f} km)",
        xy=(160, fit["sill"] * np.exp(-160 / fit["length_km"])),
        xytext=(330, 0.40),
        color=style.INK,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": style.INK_2, "lw": 0.8},
    )
    if "exp_decay_size_floor" in p.index:
        q = p.loc["exp_decay_size_floor"]
        for n, ls in ((10, ":"), (138, "--")):
            floor = q["size_max"] * n / (n + q["size_half"])
            ax.plot(
                d, floor + q["sill"] * np.exp(-d / q["length_km"]), color=style.INK_2, lw=1, ls=ls
            )
            ax.text(
                655,
                floor + q["sill"] * np.exp(-655 / q["length_km"]),
                f" size floor, {n} counties",
                color=style.INK_2,
                fontsize=8,
                va="center",
            )
    ax.axhline(0, color=style.GRID_LINE, lw=1, zorder=0)
    ax.set_xlim(0, 900)
    ax.set_ylim(-0.02, 0.5)
    ax.set_xlabel("Distance between county centroids (km)")
    ax.set_ylabel("Correlation of forecast surprises")
    ax.set_title(
        "(a) Neighbours' surprises move together\n2019-2022, pairs in the same storm", fontsize=11
    )
    ax.grid(axis="y", color=style.GRID_LINE, lw=0.6)

    # (b), (c) tail co-occurrence on 2023
    tv = tail_val[tail_val["tails"] == tails]
    for ax, group, xlabel, title in (
        (
            axes[1],
            "distance",
            "Distance between counties (km)",
            "(b) Both counties above their own 90% quantile\n2023, by distance",
        ),
        (axes[2], "size", "Counties in the storm", "(c) ... by storm size, 2023"),
    ):
        g = tv[(tv["group"] == group) & (tv["n_pairs"] >= 100)]
        bins = list(dict.fromkeys(g["bin"]))
        x = np.arange(len(bins))
        obs = g[g["structure"] == chosen].set_index("bin").loc[bins, "observed_rate"]
        cp = g[g["structure"] == chosen].set_index("bin").loc[bins, "predicted_rate"]
        ind = g[g["structure"] == "independent"].set_index("bin").loc[bins, "predicted_rate"]
        ax.plot(
            x,
            100 * obs,
            "o",
            color=style.INK,
            ms=8,
            zorder=4,
            markeredgecolor=style.SURFACE,
            markeredgewidth=1.5,
        )
        ax.plot(x, 100 * cp, color=COPULA_COLOR, lw=2, marker="o", ms=5, zorder=3)
        ax.plot(x, 100 * ind, color=INDEPENDENT_COLOR, lw=2, ls="--", zorder=2)
        last = len(bins) - 1
        top = max(100 * obs.max(), 2.5) * 1.12
        labels = [
            (100 * obs.iloc[last], "observed", style.INK),
            (100 * cp.iloc[last], "copula", style.INK),
            (100 * ind.iloc[last], "independence", style.INK_2),
        ]
        for yv, lab, col in spread_labels(labels, 0.07 * top):
            ax.text(last + 0.15, yv, lab, color=col, fontsize=9, va="center")
        ax.set_xticks(
            x, [b.replace(" km", "") for b in bins], rotation=30 if len(bins) > 6 else 0, fontsize=8
        )
        ax.set_xlim(-0.4, last + 1.6)
        ax.set_ylim(0, top)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Share of county pairs (%)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color=style.GRID_LINE, lw=0.6)
    fig.suptitle(
        f"Phase 4: dependence between counties (chosen structure: {chosen})",
        x=0.01,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    return fig


# ---------------------------------------------------------------- entry point
def main() -> None:
    import matplotlib.pyplot as plt

    from outage.config import config_hash, load_copula, load_lgbm_quantile
    from outage.data.reference import load_counties
    from outage.evaluation import copula_val as cv
    from outage.viz.maps import largest_storms

    cfg, qcfg = load_copula(), load_lgbm_quantile()
    taus, h = list(qcfg.quantiles), config_hash(cfg, qcfg)
    m = paths.METRICS_DIR
    choice = pd.read_parquet(m / "copula_choice_val.parquet")
    cop.check_hash_as(choice, h, "copula_choice_val.parquet")
    chosen = choice.loc[choice["configured"], "chosen"].item()
    tails = cfg.pit.tails
    fips, _ = cop.county_distances()
    _, R = cop.load_fit(cop.fit_dir() / f"fit_train_{tails}.npz", h)
    val = cv.load_val(cfg, qcfg)
    qc = cop.qcols(cfg.marginal, taus)
    customers = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    storms = pd.read_parquet(paths.STORMS).set_index("storm_id")
    geo = load_counties().to_crs("EPSG:5070")
    out_dir = paths.FIGURES_DIR / "copula"
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = {f: i for i, f in enumerate(fips)}

    for sid in largest_storms(val, customers, N_STORMS):
        r = np.flatnonzero(val["storm_id"].to_numpy() == sid)
        r = r[np.argsort(val["fips"].to_numpy()[r], kind="stable")]
        rows = val.iloc[r]
        ii = np.array([pos[f] for f in rows["fips"]])
        Q = rows[qc].to_numpy(float)
        E = cop.normal_draws(sid, len(r), cfg.scenarios.n, cfg.scenarios.seed)
        X_cop = cop.sample_storm(Q, taus, R[chosen].sub(ii), E)
        X_ind = cop.sample_storm(Q, taus, np.eye(len(r)), E)
        w = rows["fips"].map(customers).to_numpy(float)
        rng_c, rng_i = (np.percentile(X @ w, [10, 90]) for X in (X_cop, X_ind))
        note = (
            f"Regional total (sum of county peaks), 10-90% range over {len(E):,} scenarios: "
            f"copula {rng_c[0]:,.0f}-{rng_c[1]:,.0f}, independence {rng_i[0]:,.0f}-"
            f"{rng_i[1]:,.0f}; actual {rows['peak_frac'].to_numpy() @ w:,.0f}."
        )
        median = Q[:, taus.index(0.5)]
        s = storms.loc[sid] if sid in storms.index else None
        title = f"Storm {sid} · {len(r)} counties"
        if s is not None:
            title += f" · {s['dominant_type']} · {s['first_event_utc']:%b %d, %Y}"
        fig = scenario_figure(
            sid, rows, X_cop[:N_SHOWN], X_ind[:N_SHOWN], median, geo, customers, title, note
        )
        out = out_dir / f"copula_scenarios_{sid}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"-> {out.relative_to(paths.ROOT)}")

    fig = dependence_figure(
        pd.read_parquet(m / cop.CURVE_FILE),
        pd.read_parquet(m / cop.PARAMS_FILE),
        pd.read_parquet(m / "copula_tail_val.parquet"),
        chosen,
        tails,
    )
    out = out_dir / "copula_dependence.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"-> {out.relative_to(paths.ROOT)}")

    adj = pd.read_parquet(paths.ADJACENCY)
    mor = moran_table(
        val, R, fips, adj, taus, qc, cfg.pit.clip, cfg.scenarios.seed, ["independent", chosen]
    )
    mor.assign(config_hash=h).to_parquet(m / MORAN_FILE, index=False)
    print(
        f"\nSpatial clustering of surprises (Moran's I, adjacent counties), {len(mor)} storms "
        f"with {MIN_COUNTIES}+ counties: median observed {mor['observed'].median():.2f}, "
        f"{chosen} scenarios {mor[chosen].median():.2f}, independent "
        f"{mor['independent'].median():.2f}"
    )


if __name__ == "__main__":
    main()
