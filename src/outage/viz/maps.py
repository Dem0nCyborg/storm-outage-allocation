"""Static maps of one storm: actual vs. predicted peak outage fraction, side by side.

Both panels use the same fixed bins (``viz/style.py``), so a county that is darker on the right
was over-predicted. Counties that are not evaluation rows of the storm (outside its footprint
buffer, or excluded by a coverage flag) are drawn flat grey.

The numbers under each panel are the sum of county peaks in customers (peaks need not be
simultaneous, so this is an upper bound on customers out at any one time) and the storm's MAE
for the model next to the matching climatology baseline.

Usage:
    python -m outage.viz.maps                       # the 12 largest 2023 storms, lgbm_full_raw
    python -m outage.viz.maps --storm 20230613_01 --model lgbm_full_log
    python -m outage.viz.maps --top 30

Reads results/metrics/predictions_val.parquet (written by ``python -m outage.models.lgbm_point``)
and writes results/figures/maps/<storm_id>_<model>.png.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.viz import style

REFERENCE = {"raw": "climatology_mean", "log": "climatology_median"}


def reference_for(model: str) -> str | None:
    """The baseline that targets the same statistic as the model (raw ~ mean, log ~ median)."""
    for suffix, ref in REFERENCE.items():
        if model.endswith(f"_{suffix}"):
            return ref
    return None


def largest_storms(pred: pd.DataFrame, customers: pd.Series, n: int) -> list[str]:
    """Storms with the most customers out (sum of county peaks), largest first."""
    out = pred["peak_frac"] * pred["fips"].map(customers)
    return out.groupby(pred["storm_id"]).sum().nlargest(n).index.tolist()


def storm_comparison(storm_id: str, pred: pd.DataFrame, geo, customers: pd.Series, storms=None,
                     model: str = "lgbm_full_raw"):  # fmt: skip
    """Figure with the actual and the predicted peak_frac of one storm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = pred[pred["storm_id"] == storm_id]
    if rows.empty:
        raise KeyError(f"storm {storm_id!r} has no rows in the predictions table")
    if model not in rows.columns:
        raise KeyError(f"no predictions for model {model!r}")
    style.apply_style()
    geo = geo.sort_values("fips").reset_index(drop=True)
    county_paths = [style.geom_to_path(g) for g in geo.geometry]
    states = geo.dissolve(by="STATEFP").boundary
    in_storm = geo["fips"].isin(rows["fips"]).to_numpy()
    by_fips = rows.set_index("fips")
    ref = reference_for(model)

    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), dpi=110)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.27, wspace=0.04)
    panels = [("Actual peak", "peak_frac"), (f"Predicted peak · {model}", model)]
    for ax, (title, col) in zip(axes, panels, strict=True):
        v = geo["fips"].map(by_fips[col]).to_numpy(dtype=float)
        face = style.frac_colors(v)
        face[~in_storm] = matplotlib.colors.to_rgba(style.NOT_IN_STORM)
        ax.add_collection(style.county_collection(county_paths, facecolor=face, zorder=1))
        states.plot(ax=ax, color=style.STATE_EDGE, linewidth=0.8, zorder=3)
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.set_axis_off()
        ax.set_title(title, fontsize=11)
        total = (rows[col] * rows["fips"].map(customers)).sum()
        lines = [f"Sum of county peaks: {total:,.0f} customers"]
        if col != "peak_frac":
            mae = 100 * np.abs(rows[col] - rows["peak_frac"]).mean()
            line = f"Storm MAE: {mae:.2f} pp"
            if ref and ref in rows.columns:
                ref_mae = 100 * np.abs(rows[ref] - rows["peak_frac"]).mean()
                line += f"  ({ref}: {ref_mae:.2f} pp)"
            lines.append(line)
        ax.text(0, -0.02, "\n".join(lines), transform=ax.transAxes, va="top", color=style.INK_2)

    cax = fig.add_axes([0.22, 0.075, 0.5, 0.022])
    style.frac_legend(fig, cax=cax, label="Peak customers out (share of county customers)")
    fig.legend(
        handles=[Patch(facecolor=style.NOT_IN_STORM, edgecolor="none", label="Not in this storm")],
        loc="center left",
        bbox_to_anchor=(0.74, 0.086),
        frameon=False,
        fontsize=8,
        labelcolor=style.INK_2,
    )
    head = f"Storm {storm_id} · {len(rows)} counties"
    if storms is not None:
        s = storms[storms["storm_id"] == storm_id]
        if not s.empty:
            s = s.iloc[0]
            head += f" · {s['dominant_type']} · {s['first_event_utc']:%b %d, %Y}"
    fig.suptitle(head, x=0.02, y=0.97, ha="left", fontsize=13, fontweight="bold")
    return fig


def main(argv=None) -> None:
    import matplotlib.pyplot as plt

    from outage.viz.animate import load_geometry

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--storm", nargs="*", help="storm ids (default: the --top largest)")
    ap.add_argument("--model", default="lgbm_full_raw")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args(argv)

    pred = pd.read_parquet(paths.METRICS_DIR / "predictions_val.parquet")
    customers = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    storms = pd.read_parquet(paths.STORMS)
    geo = load_geometry()
    ids = a.storm or largest_storms(pred, customers, a.top)
    out_dir = paths.FIGURES_DIR / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        fig = storm_comparison(sid, pred, geo, customers, storms, model=a.model)
        out = out_dir / f"{sid}_{a.model}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"-> {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
