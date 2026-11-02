"""Shared look for every map and plot: palette, outage-fraction bins, county drawing helpers.

Outage fraction is a magnitude, so it uses ONE hue (blue), light -> dark, in fixed bins that are
the same in every map and every animation frame, so two storms or two frames can be compared by
eye. Missing data ("blank" or "feed down" in the grid) is never a blue shade: it gets a hatched
neutral texture, so "no data" can't be read as "no outage".
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path

# Surfaces and ink (light mode; these are static PNG / MP4 files)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"  # secondary text, axes
GRID_LINE = "#e4e3df"
EDGE = "#ffffff"  # county borders: a thin surface-colored gap between fills
STATE_EDGE = "#52514e"
NO_DATA_FACE = "#f0efec"
NO_DATA_HATCH = "#8f8e88"
NOT_IN_STORM = "#f0efec"

# Sequential blue, light -> dark (validated reference palette, steps 100..700)
BLUE = {
    100: "#cde2fb", 200: "#9ec5f4", 300: "#6da7ec", 400: "#3987e5",
    450: "#2a78d6", 500: "#256abf", 550: "#1c5cab", 600: "#184f95", 700: "#0d366b",
}  # fmt: skip
LINE = BLUE[500]

# Outage fraction bins (fraction of the county's customers). Skewed on purpose: most storm-county
# peaks are under 1%, and the ones that matter for crews are 5% and up.
FRAC_EDGES = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0])
FRAC_LABELS = ["0", "0.5%", "1%", "2%", "5%", "10%", "20%", "40%", "100%"]
FRAC_COLORS = [BLUE[s] for s in (100, 200, 300, 400, 500, 550, 600, 700)]
FRAC_CMAP = ListedColormap(FRAC_COLORS)
FRAC_NORM = BoundaryNorm(FRAC_EDGES, FRAC_CMAP.N)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": GRID_LINE,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "hatch.linewidth": 0.6,
        }
    )


def frac_colors(values) -> np.ndarray:
    """RGBA per value; NaN gets a transparent face (the hatch layer marks it)."""
    v = np.asarray(values, dtype=float)
    rgba = FRAC_CMAP(FRAC_NORM(np.clip(np.nan_to_num(v, nan=0.0), 0, 1)))
    rgba[np.isnan(v)] = (0, 0, 0, 0)
    return rgba


# --------------------------------------------------------------------------- county drawing
def geom_to_path(geom) -> Path:
    """One matplotlib Path for a (Multi)Polygon, holes included.

    Matplotlib fills by the nonzero winding rule, so a hole is only left empty if it winds the
    opposite way to its exterior. Rings are oriented explicitly (exterior counter-clockwise,
    holes clockwise) because source files don't guarantee it."""
    from shapely.geometry.polygon import orient

    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    verts, codes = [], []
    for poly in (orient(p, sign=1.0) for p in polys):
        for ring in [poly.exterior, *poly.interiors]:
            xy = np.asarray(ring.coords)
            verts.append(xy)
            codes.append([Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY])
    return Path(np.concatenate(verts), np.concatenate(codes))


def county_collection(paths: list[Path], **kw) -> PatchCollection:
    kw = {"edgecolor": EDGE, "linewidth": 0.4, **kw}
    return PatchCollection([PathPatch(p) for p in paths], **kw)


def hatch_collection(paths: list[Path]) -> PatchCollection:
    return PatchCollection(
        [PathPatch(p) for p in paths],
        facecolor=NO_DATA_FACE,
        edgecolor=NO_DATA_HATCH,
        hatch="////",
        linewidth=0.0,
        zorder=2,
    )


def frac_legend(fig, ax=None, cax=None, label="Customers out (share of county customers)"):
    """Discrete color legend with equal-width bins. Placed under `ax`, or drawn in `cax`."""
    sm = mpl.cm.ScalarMappable(cmap=FRAC_CMAP, norm=FRAC_NORM)
    placement = {"cax": cax} if cax is not None else {"ax": ax, "fraction": 0.035, "pad": 0.02}
    cb = fig.colorbar(
        sm,
        orientation="horizontal",
        aspect=40,
        spacing="uniform",
        ticks=FRAC_EDGES,
        **placement,
    )
    cb.ax.set_xticklabels(FRAC_LABELS)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, colors=INK_2)
    cb.set_label(label, color=INK_2, fontsize=9)
    return cb


def no_data_handle(label="No data (utility silent or feed down)"):
    from matplotlib.patches import Patch

    return Patch(
        facecolor=NO_DATA_FACE, edgecolor=NO_DATA_HATCH, hatch="////", linewidth=0, label=label
    )
