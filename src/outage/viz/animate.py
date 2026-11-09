"""Play back a storm: county outage fraction over the storm window, from the 15-minute grid.

Top: every study county, colored by customers out / county customers at that moment, in the
fixed bins of ``viz/style.py``. Counties whose value is missing at that moment (utility silent,
or the national feed down) are hatched, never drawn as zero. Bottom: total customers out across
all counties, with the NOAA event period shaded and a cursor at the current frame.

The window is the storm's own: issue time (first NOAA event - pad_before_hours) to
last event + pad_after_hours, from config/targets.yaml.

Usage:
    python -m outage.viz.animate                     # Isaias, 20200804_02
    python -m outage.viz.animate 20230613_01 --step 30min --fps 12
    python -m outage.viz.animate 20200804_02 --format gif

Writes results/figures/animations/<storm_id>.mp4 (needs ffmpeg; `brew install ffmpeg`) or a
GIF when ffmpeg is missing or --format gif is given.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from outage import paths
from outage.config import load_targets
from outage.viz import style

DEFAULT_STORM = "20200804_02"  # Isaias
SLOT = pd.Timedelta(minutes=15)
LOCAL_TZ = "America/New_York"


@dataclass
class StormPlayback:
    storm_id: str
    dominant_type: str
    first_event: pd.Timestamp
    last_event: pd.Timestamp
    frac: pd.DataFrame  # index: 15-min UTC slots; columns: fips; NaN = no data
    customers: pd.Series  # fips -> denominator


def load_geometry():
    """Study counties in an equal-area projection (metres), sorted by fips."""
    from outage.data.reference import load_counties

    return load_counties().to_crs("EPSG:5070")


def storm_window(storm_id: str, storms: pd.DataFrame | None = None):
    storms = pd.read_parquet(paths.STORMS) if storms is None else storms
    hit = storms[storms["storm_id"] == storm_id]
    if hit.empty:
        raise KeyError(f"unknown storm_id {storm_id!r} (see data/interim/storms.parquet)")
    s = hit.iloc[0]
    sw = load_targets().storm_window
    t0 = s["first_event_utc"] - pd.Timedelta(hours=sw.pad_before_hours)
    t1 = s["last_event_utc"] + pd.Timedelta(hours=sw.pad_after_hours)
    return t0, t1, s


def grid_fraction(grid: pd.DataFrame, fips: list[str], customers: pd.Series) -> pd.DataFrame:
    """Long grid rows (fips, ts, customers_out) -> wide fraction table, NaN where there is no
    value. A county with no row at all in a slot is also NaN (never silently zero)."""
    wide = grid.pivot_table(index="ts", columns="fips", values="customers_out", dropna=False)
    wide = wide.reindex(columns=fips)
    return wide.div(customers.reindex(fips), axis=1)


def load_storm(storm_id: str, fips: list[str]) -> StormPlayback:
    t0, t1, s = storm_window(storm_id)
    glob = (paths.GRID_DIR / "grid_*.parquet").as_posix()
    grid = duckdb.execute(
        f"SELECT fips, ts, customers_out FROM '{glob}' WHERE ts >= ? AND ts <= ? ORDER BY ts",
        [t0.to_pydatetime(), t1.to_pydatetime()],
    ).df()
    if grid.empty:
        raise ValueError(f"no grid rows between {t0} and {t1}")
    customers = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    frac = grid_fraction(grid, fips, customers)
    full = pd.date_range(frac.index.min(), frac.index.max(), freq=SLOT)
    return StormPlayback(
        storm_id=storm_id,
        dominant_type=str(s["dominant_type"]),
        first_event=s["first_event_utc"],
        last_event=s["last_event_utc"],
        frac=frac.reindex(full),
        customers=customers.reindex(fips),
    )


def fmt_customers(n: float) -> str:
    if np.isnan(n):
        return "no data"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M customers out"
    if n >= 1e3:
        return f"{n / 1e3:.0f}k customers out"
    return f"{n:.0f} customers out"


def frame_times(index: pd.DatetimeIndex, step: str) -> pd.DatetimeIndex:
    every = pd.Timedelta(step)
    if every < SLOT or every % SLOT:
        raise ValueError(f"step must be a multiple of 15 minutes, got {step!r}")
    return index[:: int(every / SLOT)]


def render(pb: StormPlayback, geo, step: str = "1h", fps: int = 10, out=None, fmt=None):
    """Write the animation. Returns the output path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import animation

    style.apply_style()
    if fmt is None:
        fmt = "mp4" if animation.writers.is_available("ffmpeg") else "gif"
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"format must be mp4 or gif, got {fmt!r}")
    out = out or paths.FIGURES_DIR / "animations" / f"{pb.storm_id}.{fmt}"
    out.parent.mkdir(parents=True, exist_ok=True)

    geo = geo.set_index("fips").loc[pb.frac.columns]
    county_paths = [style.geom_to_path(g) for g in geo.geometry]
    states = geo.dissolve(by="STATEFP").boundary
    times = frame_times(pb.frac.index, step)
    total = (pb.frac * pb.customers).sum(axis=1, min_count=1) / 1e3
    n_missing = pb.frac.isna().sum(axis=1)

    fig = plt.figure(figsize=(9.6, 9.6), dpi=100)  # 960 x 960 px (H.264 needs even sizes)
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1], hspace=0.14)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.93, bottom=0.06)
    ax = fig.add_subplot(gs[0])
    ax_t = fig.add_subplot(gs[1])

    counties = style.county_collection(county_paths, zorder=1)
    ax.add_collection(counties)
    states.plot(ax=ax, color=style.STATE_EDGE, linewidth=0.9, zorder=3)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_axis_off()
    style.frac_legend(fig, ax)
    ax.legend(
        handles=[style.no_data_handle()],
        loc="lower left",
        frameon=False,
        fontsize=8,
        labelcolor=style.INK_2,
    )
    title = ax.set_title("", loc="left", fontsize=13)
    subtitle = ax.text(0, 1.0, "", transform=ax.transAxes, va="bottom", color=style.INK_2)

    ax_t.axvspan(pb.first_event, pb.last_event, color=style.GRID_LINE, lw=0, label="NOAA events")
    ax_t.plot(total.index, total.to_numpy(), color=style.LINE, lw=2)
    cursor = ax_t.axvline(times[0], color=style.INK_2, lw=1)
    ax_t.set_ylabel("Customers out\n(thousands)")
    ax_t.set_ylim(bottom=0)
    ax_t.grid(axis="y", color=style.GRID_LINE, lw=0.6)
    ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_t.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=style.INK_2)
    ax_t.set_xlim(pb.frac.index[0], pb.frac.index[-1])
    ax_t.set_xlabel("UTC")

    hatch = [None]

    def draw(t):
        v = pb.frac.loc[t].to_numpy()
        counties.set_facecolor(style.frac_colors(v))
        if hatch[0] is not None:
            hatch[0].remove()
        missing = [county_paths[i] for i in np.flatnonzero(np.isnan(v))]
        hatch[0] = style.hatch_collection(missing)
        ax.add_collection(hatch[0])
        local = t.tz_localize("UTC").tz_convert(LOCAL_TZ)
        title.set_text(f"Storm {pb.storm_id} · {pb.dominant_type}")
        tot_txt = fmt_customers(total.loc[t] * 1e3)
        subtitle.set_text(
            f"{t:%a %b %d, %H:%M} UTC ({local:%H:%M} ET)  ·  {tot_txt}  ·  "
            f"{n_missing.loc[t]} of {len(v)} counties without data"
        )
        cursor.set_xdata([t, t])
        return counties, hatch[0], title, subtitle, cursor

    anim = animation.FuncAnimation(fig, draw, frames=times, interval=1000 / fps, blit=False)
    if fmt == "mp4":
        writer = animation.FFMpegWriter(
            fps=fps, codec="h264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"]
        )
    else:
        writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("storm_id", nargs="?", default=DEFAULT_STORM)
    ap.add_argument("--step", default="1h", help="time between frames (multiple of 15min)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--format", choices=["mp4", "gif"], default=None)
    a = ap.parse_args(argv)
    geo = load_geometry()
    pb = load_storm(a.storm_id, list(geo["fips"]))
    out = render(pb, geo, step=a.step, fps=a.fps, fmt=a.format)
    print(f"{len(frame_times(pb.frac.index, a.step))} frames -> {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
