"""Interactive storm playback: one self-contained HTML page per storm (works offline).

Same data and colors as ``viz/animate.py`` (the MP4), but you drive it:

* time slider, play / pause, playback speed, "jump to peak";
* scroll wheel over the map or the chart steps through time (1 h per notch, 15 min with Shift);
  pinch or Ctrl/Cmd + scroll zooms the map, drag pans, double-click resets the view;
* hover a county for its name, share out and customers out (or "no data");
* click or drag on the bottom chart to jump to that moment; arrow keys and Space work too;
* a table of the most affected counties at the current moment.

Usage:
    python -m outage.viz.playback                      # Isaias, 20200804_02
    python -m outage.viz.playback 20230401_01 20230907_03

Writes results/figures/playback/<storm_id>.html; open it in any browser.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from outage import paths
from outage.viz import style
from outage.viz.animate import DEFAULT_STORM, SLOT, StormPlayback, load_geometry, load_storm

TEMPLATE = Path(__file__).with_name("playback.html")
WIDTH = 900  # SVG user units across the map
SIMPLIFY_M = 250  # county outlines are simplified to ~250 m (EPSG:5070 metres): ~5x smaller file
STATE_ABBR = {"34": "NJ", "36": "NY", "42": "PA"}


def _rings(geom):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        yield p.exterior.coords
        yield from (r.coords for r in p.interiors)


def _lines(geom):
    if geom.geom_type == "LineString":
        yield geom.coords
    else:
        yield from (g.coords for g in geom.geoms if g.geom_type == "LineString")


def svg_transform(bounds, width: int = WIDTH):
    """Map projected metres to SVG units: x right, y DOWN (SVG), aspect kept."""
    minx, miny, maxx, maxy = bounds
    s = width / (maxx - minx)

    def to_svg(coords, close: bool) -> str:
        xy = np.asarray(coords)[:, :2]
        x, y = (xy[:, 0] - minx) * s, (maxy - xy[:, 1]) * s
        body = "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(x, y, strict=True))
        return f"M{body}{'Z' if close else ''}"

    return to_svg, round((maxy - miny) * s, 1)


def payload(pb: StormPlayback, geo) -> dict:
    """Everything the page needs, as plain JSON types."""
    geo = geo.set_index("fips").loc[list(pb.frac.columns)]
    to_svg, height = svg_transform(geo.total_bounds)
    simple = geo.geometry.simplify(SIMPLIFY_M, preserve_topology=True)
    states = geo.dissolve(by="STATEFP").boundary.simplify(SIMPLIFY_M)
    out = (pb.frac * pb.customers).round()
    counties = []
    for fips, g in zip(geo.index, simple, strict=True):
        vals = out[fips].to_numpy()
        counties.append(
            {
                "fips": fips,
                "name": str(geo.at[fips, "NAME"]),
                "state": STATE_ABBR.get(str(geo.at[fips, "STATEFP"]), str(geo.at[fips, "STATEFP"])),
                "customers": int(pb.customers[fips]),
                "d": "".join(to_svg(r, close=True) for r in _rings(g)),
                "out": [None if np.isnan(v) else int(v) for v in vals],
            }
        )
    iso = "%Y-%m-%dT%H:%M:%SZ"
    return {
        "storm_id": pb.storm_id,
        "dominant_type": pb.dominant_type,
        "first_event": pb.first_event.strftime(iso),
        "last_event": pb.last_event.strftime(iso),
        "t0": pb.frac.index[0].strftime(iso),
        "step_min": int(SLOT / pd.Timedelta(minutes=1)),
        "n": len(pb.frac),
        "width": WIDTH,
        "height": height,
        "states": "".join(to_svg(c, close=False) for g in states for c in _lines(g)),
        "counties": counties,
        "bins": {
            "edges": [float(e) for e in style.FRAC_EDGES],
            "labels": style.FRAC_LABELS,
            "colors": style.FRAC_COLORS,
        },
    }


def render_html(data: dict) -> str:
    """Fill the template. '</' is escaped so the JSON can't close its <script> tag early."""
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8")
    if page.count("__PAYLOAD__") != 1:
        raise RuntimeError("playback.html must contain exactly one __PAYLOAD__ placeholder")
    return page.replace("__PAYLOAD__", blob).replace("__TITLE__", f"Storm {data['storm_id']}")


def write(storm_id: str, geo=None, out_dir: Path | None = None) -> Path:
    geo = load_geometry() if geo is None else geo
    pb = load_storm(storm_id, list(geo["fips"]))
    out_dir = out_dir or paths.FIGURES_DIR / "playback"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{storm_id}.html"
    out.write_text(render_html(payload(pb, geo)), encoding="utf-8")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("storm_ids", nargs="*", default=[DEFAULT_STORM])
    a = ap.parse_args(argv)
    geo = load_geometry()
    for sid in a.storm_ids:
        out = write(sid, geo)
        size = out.stat().st_size / 1e6
        print(f"-> {out.relative_to(paths.ROOT)} ({size:.1f} MB); open it in a browser")


if __name__ == "__main__":
    main()
