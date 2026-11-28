"""9 x 9 ERA5 weather patches, one per panel row, for the Phase 3 CNN (roadmap 3.3).
Settings: ``config/grids.yaml``; data: ``make era5`` (``data/raw/era5/``).

For every storm, each weather variable is summarized over the whole ERA5 grid, over the same hours
the tabular ``fc_*`` features use (``[issue_time, last event + post_event_hours]``), plus one
pre-storm channel over ``[issue_time - pre_hours, issue_time)``. Then, for each county in the
storm, the ``size x size`` block of grid cells centred on the cell nearest the county's
representative point is cut out. Rows run north to south, columns west to east.

ERA5 timing: a value at valid time t is the hour ending at t (accumulations and maximum gusts
over (t - 1h, t]); an hour is in a window when its valid time is. Open-Meteo's hourly values,
used by the tabular features, follow the same convention.

Channels (units in the names):
  max_gust_kt         maximum 10 m wind gust                        (ERA5 fg10, m/s -> kt)
  max_wind_kt         maximum 10 m wind speed                       (from u10, v10)
  total_precip_mm     total precipitation                           (tp, m -> mm)
  max_precip_1h_mm    wettest hour
  total_snow_mm       snowfall, water equivalent                    (sf, m -> mm)
  freezing_precip_mm  liquid precipitation in hours at or below 0 C: tp - sf, as for
                      fc_freezing_precip (ice accretion)
  min_temp_c          minimum 2 m temperature                       (t2m, K -> C)
  pressure_drop_hpa   sea-level pressure at the window's first hour minus its minimum
  min_pressure_hpa    minimum sea-level pressure (msl, Pa -> hPa)
  pre_precip_72h_mm   precipitation over the pre_hours before issue_time (wet ground)

A row whose windows are missing any hour gets NaN and its ``coverage`` (share of hours present)
below 1, so an incomplete download is visible instead of silently thin.

Run ``python -m outage.features.grids`` (``make grids``) after ``make era5``: writes
``data/processed/grids.npz`` with X (rows, channels, size, size) in panel row order, plus
storm_id, fips, coverage and the channel names.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from outage import paths
from outage.config import GridsCfg, load_grids, load_targets

MS_TO_KT = 1.0 / 0.514444
FREEZING_K = 273.15
CHANNELS = (
    "max_gust_kt",
    "max_wind_kt",
    "total_precip_mm",
    "max_precip_1h_mm",
    "total_snow_mm",
    "freezing_precip_mm",
    "min_temp_c",
    "pressure_drop_hpa",
    "min_pressure_hpa",
    "pre_precip_72h_mm",
)
NEEDED = ("fg10", "u10", "v10", "tp", "sf", "t2m", "msl")


# --------------------------------------------------------------------------- the ERA5 store
@dataclass
class Hours:
    """Hourly fields over the full grid: times (T,), and one (T, n_lat, n_lon) array per
    variable."""

    times: pd.DatetimeIndex
    data: dict[str, np.ndarray]


class Era5Store:
    """The downloaded ERA5 months (from ``manifest.json``), loaded a month at a time on demand
    and kept for a few months, since storms are processed in time order."""

    def __init__(self, root=None, cache_months: int = 3):
        import json

        self.root = root or paths.ERA5_DIR
        f = self.root / "manifest.json"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: run `make era5` first")
        man = json.loads(f.read_text())
        self.pieces: dict[tuple[int, int], list[list[str]]] = {}
        for p in man.values():
            self.pieces.setdefault((p["year"], p["month"]), []).append(p["files"])
        self._cache: OrderedDict[tuple[int, int], Hours] = OrderedDict()
        self.cache_months = cache_months
        self.lat: np.ndarray | None = None
        self.lon: np.ndarray | None = None

    def _read_month(self, ym: tuple[int, int]) -> Hours | None:
        import xarray as xr

        if ym not in self.pieces:
            return None
        frames: dict[pd.Timestamp, dict[str, np.ndarray]] = {}
        for files in self.pieces[ym]:
            for name in files:
                with xr.open_dataset(self.root / name, engine="h5netcdf") as ds:
                    tname = "valid_time" if "valid_time" in ds.coords else "time"
                    lat, lon = ds["latitude"].values, ds["longitude"].values
                    if lat[0] < lat[-1]:  # always north to south
                        ds = ds.isel(latitude=slice(None, None, -1))
                        lat = lat[::-1]
                    self._check_grid(lat, lon)
                    times = pd.to_datetime(ds[tname].values)
                    for v in ds.data_vars:
                        if v in NEEDED:
                            arr = ds[v].values.astype("float32")
                            for k, t in enumerate(times):
                                frames.setdefault(t, {})[v] = arr[k]
        times = pd.DatetimeIndex(sorted(frames))
        data = {
            v: np.stack([frames[t].get(v, self._nan()) for t in times]).astype("float32")
            for v in NEEDED
        }
        return Hours(times, data)

    def _nan(self) -> np.ndarray:
        return np.full((len(self.lat), len(self.lon)), np.nan, "float32")

    def _check_grid(self, lat, lon) -> None:
        if self.lat is None:
            self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        elif not (np.allclose(lat, self.lat) and np.allclose(lon, self.lon)):
            raise ValueError("ERA5 files do not share one grid")

    def month(self, ym: tuple[int, int]) -> Hours | None:
        if ym in self._cache:
            self._cache.move_to_end(ym)
            return self._cache[ym]
        h = self._read_month(ym)
        if h is not None:
            self._cache[ym] = h
            while len(self._cache) > self.cache_months:
                self._cache.popitem(last=False)
        return h

    def window(self, start: pd.Timestamp, end: pd.Timestamp, closed: str = "both") -> Hours:
        """Hours whose valid time is in [start, end] (closed="both") or [start, end)
        (closed="left"). Missing hours are simply absent from the result."""
        months = pd.period_range(start, end, freq="M")
        parts = [h for m in months if (h := self.month((m.year, m.month))) is not None]
        if not parts:
            return Hours(pd.DatetimeIndex([]), {v: np.empty((0, 0, 0), "float32") for v in NEEDED})
        times = parts[0].times.append([p.times for p in parts[1:]])
        data = {v: np.concatenate([p.data[v] for p in parts]) for v in NEEDED}
        keep = (times >= start) & ((times <= end) if closed == "both" else (times < end))
        return Hours(times[keep], {v: a[keep] for v, a in data.items()})


# --------------------------------------------------------------------------- channels
def expected_hours(start: pd.Timestamp, end: pd.Timestamp, closed: str = "both") -> int:
    """Whole hours with valid time in the window."""
    first = start.ceil("h")
    last = end.floor("h")
    if closed == "left" and last == end:
        last -= pd.Timedelta(hours=1)
    return max(0, int((last - first) / pd.Timedelta(hours=1)) + 1)


def storm_channels(fc: Hours, pre: Hours) -> np.ndarray:
    """(len(CHANNELS), n_lat, n_lon) summary fields for one storm (NaN where no hours)."""
    if len(fc.times) == 0:
        raise ValueError("no ERA5 hours in the forecast window")
    d = fc.data
    wind = np.hypot(d["u10"], d["v10"])
    tp_mm, sf_mm = d["tp"] * 1000.0, d["sf"] * 1000.0
    frozen = d["t2m"] <= FREEZING_K
    freezing = np.clip(np.where(frozen, tp_mm - sf_mm, 0.0).sum(0), 0.0, None)
    msl = d["msl"] / 100.0
    pre_tp = pre.data["tp"] * 1000.0 if len(pre.times) else None
    out = [
        d["fg10"].max(0) * MS_TO_KT,
        wind.max(0) * MS_TO_KT,
        tp_mm.sum(0),
        tp_mm.max(0),
        sf_mm.sum(0),
        freezing,
        d["t2m"].min(0) - FREEZING_K,
        msl[0] - msl.min(0),
        msl.min(0),
        pre_tp.sum(0) if pre_tp is not None else np.full(msl.shape[1:], np.nan),
    ]
    return np.stack(out).astype("float32")


def patch_index(lat: np.ndarray, lon: np.ndarray, y: float, x: float, size: int):
    """(row slice, column slice) of the size x size block centred on the cell nearest (y, x).
    Raises if the block would leave the grid."""
    i, j = int(np.abs(lat - y).argmin()), int(np.abs(lon - x).argmin())
    h = size // 2
    if i - h < 0 or j - h < 0 or i + h >= len(lat) or j + h >= len(lon):
        raise ValueError(f"a {size}x{size} patch around ({y}, {x}) leaves the ERA5 area")
    return slice(i - h, i + h + 1), slice(j - h, j + h + 1)


# --------------------------------------------------------------------------- build
def build(panel: pd.DataFrame, store: Era5Store, cfg: GridsCfg, post_hours: int,
          log=print) -> dict:  # fmt: skip
    """Patches for every panel row, in panel order. Returns the arrays to save."""
    size, pre_h = cfg.patch.size, cfg.era5.pre_hours
    n = len(panel)
    X = np.full((n, len(CHANNELS), size, size), np.nan, "float32")
    coverage = np.zeros(n, "float32")
    centre = np.full((n, 2), np.nan)
    pos = pd.Series(np.arange(n), index=panel.index)
    storms = (
        panel.groupby("storm_id")
        .agg(issue=("issue_time", "first"), last=("last_event_utc", "first"))
        .sort_values("issue")
    )
    for k, (sid, st) in enumerate(storms.iterrows(), 1):
        fc_end = st["last"] + pd.Timedelta(hours=post_hours)
        pre_start = st["issue"] - pd.Timedelta(hours=pre_h)
        fc = store.window(st["issue"], fc_end, "both")
        pre = store.window(pre_start, st["issue"], "left")
        want = expected_hours(st["issue"], fc_end) + expected_hours(pre_start, st["issue"], "left")
        cov = (len(fc.times) + len(pre.times)) / want if want else 0.0
        rows = panel.index[panel["storm_id"] == sid]
        if len(fc.times) == 0:
            coverage[pos[rows]] = 0.0
            continue
        fields = storm_channels(fc, pre)
        if cov < 1:
            fields[:] = np.nan  # an incomplete window would bias every channel: mark it
        for r in rows:
            y, x = panel.at[r, "county_lat"], panel.at[r, "county_lon"]
            si, sj = patch_index(store.lat, store.lon, y, x, size)
            X[pos[r]] = fields[:, si, sj]
            coverage[pos[r]] = cov
            centre[pos[r]] = (
                store.lat[(si.start + si.stop) // 2],
                store.lon[(sj.start + sj.stop) // 2],
            )
        if k % 200 == 0:
            log(f"  {k}/{len(storms)} storms")
    return {
        "X": X,
        "storm_id": panel["storm_id"].to_numpy(str),
        "fips": panel["fips"].to_numpy(str),
        "coverage": coverage,
        "centre_latlon": centre,
        "channels": np.array(CHANNELS),
    }


def load(path=None, panel: pd.DataFrame | None = None) -> dict:
    """Read grids.npz; with `panel`, check that its rows line up with the panel's."""
    f = path or paths.GRIDS
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `make grids` first")
    with np.load(f, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if panel is not None and not (
        np.array_equal(out["storm_id"], panel["storm_id"].to_numpy(str))
        and np.array_equal(out["fips"], panel["fips"].to_numpy(str))
    ):
        raise RuntimeError("grids.npz rows do not match the panel: rerun `make grids`")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--allow-missing", action="store_true",
        help="write the file even if some rows lack ERA5 hours (testing only)",
    )  # fmt: skip
    a = ap.parse_args(argv)
    cfg = load_grids()
    panel = pd.read_parquet(paths.PANEL)
    store = Era5Store()
    out = build(panel, store, cfg, load_targets().weather.post_event_hours)
    full = out["coverage"] >= 1
    print(f"grids: {len(panel):,} rows, {full.sum():,} with every hour "
          f"({full.mean():.1%}); patch {cfg.patch.size}x{cfg.patch.size}, "
          f"{len(CHANNELS)} channels")  # fmt: skip
    if not full.all():
        miss = panel.loc[~full, "issue_time"].dt.to_period("M").value_counts().sort_index()
        print("rows missing ERA5 hours, by issue month:\n" + miss.to_string())
        if not a.allow_missing:
            raise SystemExit("ERA5 download incomplete: finish `make era5` (or --allow-missing)")
    np.savez_compressed(paths.GRIDS, **out)
    ok = out["X"][full]
    print("channel means over complete rows (centre cell):")
    c = cfg.patch.size // 2
    for i, name in enumerate(CHANNELS):
        print(f"  {name:20s} {np.nanmean(ok[:, i, c, c]):8.2f}")
    print(f"-> {paths.GRIDS}")


if __name__ == "__main__":
    main()
