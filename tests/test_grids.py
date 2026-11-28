"""ERA5 weather patches: windows and hour counting, every channel's arithmetic and units, patch
centring and orientation, months stitched together, and incomplete downloads made visible."""

import json

import numpy as np
import pandas as pd
import pytest

from outage.config import load_grids
from outage.features import grids as g

LAT = np.arange(42.0, 38.99, -0.25)  # 13 rows, north to south
LON = np.arange(-77.0, -73.99, 0.25)  # 13 columns


def _write_month(root, year, month, days, fill, name="m"):
    """One month of hourly ERA5-like fields; fill(t, var) -> value or 2-D array."""
    import xarray as xr

    t = pd.DatetimeIndex(
        [pd.Timestamp(year, month, d) + pd.Timedelta(hours=h) for d in days for h in range(24)]
    )
    data = {}
    for v in g.NEEDED:
        arr = np.empty((len(t), len(LAT), len(LON)), "float32")
        for k, tt in enumerate(t):
            arr[k] = fill(tt, v)
        data[v] = (("valid_time", "latitude", "longitude"), arr)
    f = f"{name}_{year}-{month:02d}.nc"
    xr.Dataset(data, coords={"valid_time": t, "latitude": LAT, "longitude": LON}).to_netcdf(
        root / f, engine="h5netcdf"
    )
    return {"year": year, "month": month, "days": list(days), "files": [f]}


def _store(tmp_path, months, fill):
    man = {
        f"p{i}": _write_month(tmp_path, y, m, d, fill, f"p{i}")
        for i, (y, m, d) in enumerate(months)
    }
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    return g.Era5Store(tmp_path)


def calm(t, v):
    """A dull, dry day: 10 C, 1013 hPa, light wind."""
    return {"fg10": 5.0, "u10": 3.0, "v10": 4.0, "tp": 0.0, "sf": 0.0, "t2m": 283.15,
            "msl": 101300.0}[v]  # fmt: skip


# --------------------------------------------------------------------------- windows
def test_expected_hours_counts_valid_times_in_the_window():
    s, e = pd.Timestamp("2020-03-01 05:30"), pd.Timestamp("2020-03-02 05:30")
    assert g.expected_hours(s, e) == 24  # 06:00 .. 05:00 next day
    assert g.expected_hours(pd.Timestamp("2020-03-01 05:00"), pd.Timestamp("2020-03-01 08:00")) == 4
    assert g.expected_hours(pd.Timestamp("2020-03-01 05:00"), pd.Timestamp("2020-03-01 08:00"),
                            "left") == 3  # fmt: skip


def test_window_spans_months_and_respects_closed_ends(tmp_path):
    store = _store(tmp_path, [(2020, 1, [31]), (2020, 2, [1])], calm)
    w = store.window(pd.Timestamp("2020-01-31 22:00"), pd.Timestamp("2020-02-01 02:00"))
    assert list(w.times.hour) == [22, 23, 0, 1, 2] and w.data["t2m"].shape == (5, 13, 13)
    w2 = store.window(pd.Timestamp("2020-01-31 22:00"), pd.Timestamp("2020-02-01 02:00"), "left")
    assert len(w2.times) == 4
    assert len(store.window(pd.Timestamp("2021-05-01"), pd.Timestamp("2021-05-02")).times) == 0


# --------------------------------------------------------------------------- channels
def test_every_channel_is_computed_in_the_stated_units():
    times = pd.date_range("2020-03-01 00:00", periods=4, freq="h")
    shape = (4, 1, 1)

    def arr(*v):
        return np.array(v, "float32").reshape(shape)

    fc = g.Hours(times, {
        "fg10": arr(10, 20, 15, 5),                      # m/s
        "u10": arr(3, 0, 6, 0), "v10": arr(4, 0, 8, 0),  # speeds 5, 0, 10, 0 m/s
        "tp": arr(0.001, 0.004, 0.002, 0.0),             # 1, 4, 2, 0 mm
        "sf": arr(0.0, 0.001, 0.0, 0.0),                 # 1 mm water-equivalent snow in hour 2
        "t2m": arr(275.15, 272.15, 273.15, 280.15),      # 2, -1, 0, 7 C
        "msl": arr(101000, 100500, 99800, 100100),       # hPa: 1010, 1005, 998, 1001
    })  # fmt: skip
    pre = g.Hours(times[:3], {**fc.data, "tp": arr(0.003, 0.003, 0.003, 0)[:3]})
    c = dict(zip(g.CHANNELS, g.storm_channels(fc, pre)[:, 0, 0], strict=True))
    assert c["max_gust_kt"] == pytest.approx(20 / 0.514444)
    assert c["max_wind_kt"] == pytest.approx(10 / 0.514444)
    assert c["total_precip_mm"] == pytest.approx(7.0)
    assert c["max_precip_1h_mm"] == pytest.approx(4.0)
    assert c["total_snow_mm"] == pytest.approx(1.0)
    # hours at or below 0 C: hour 2 (-1 C: 4 mm - 1 mm snow) and hour 3 (0 C: 2 mm) -> 5 mm
    assert c["freezing_precip_mm"] == pytest.approx(5.0)
    assert c["min_temp_c"] == pytest.approx(-1.0)
    assert c["pressure_drop_hpa"] == pytest.approx(12.0)  # 1010 at the start, 998 minimum
    assert c["min_pressure_hpa"] == pytest.approx(998.0)
    assert c["pre_precip_72h_mm"] == pytest.approx(9.0)


def test_an_empty_forecast_window_is_an_error():
    empty = g.Hours(pd.DatetimeIndex([]), {v: np.empty((0, 1, 1)) for v in g.NEEDED})
    with pytest.raises(ValueError, match="no ERA5 hours"):
        g.storm_channels(empty, empty)


# --------------------------------------------------------------------------- patches
def test_patch_is_centred_on_the_nearest_cell_and_runs_north_to_south():
    si, sj = g.patch_index(LAT, LON, 40.6, -75.4, 9)
    assert LAT[(si.start + si.stop) // 2] == 40.5 and LON[(sj.start + sj.stop) // 2] == -75.5
    assert LAT[si][0] > LAT[si][-1] and LON[sj][0] < LON[sj][-1]
    with pytest.raises(ValueError, match="leaves the ERA5 area"):
        g.patch_index(LAT, LON, 41.6, -75.5, 9)


def _panel(rows):
    return pd.DataFrame(rows).assign(
        issue_time=lambda d: pd.to_datetime(d["issue_time"]),
        last_event_utc=lambda d: pd.to_datetime(d["last_event_utc"]),
    )


def test_build_cuts_one_patch_per_row_in_panel_order(tmp_path):
    def field(t, v):
        if v == "t2m":  # temperature encodes position: 273.15 + latitude - longitude / 100
            return (273.15 + LAT[:, None] - LON[None, :] / 100).astype("float32")
        if v == "tp":
            return 0.001  # 1 mm every hour
        return calm(t, v)

    store = _store(tmp_path, [(2020, 3, list(range(1, 11)))], field)
    panel = _panel([
        {"storm_id": "b", "fips": "2", "county_lat": 40.1, "county_lon": -75.0,
         "issue_time": "2020-03-06 00:00", "last_event_utc": "2020-03-07 00:00"},
        {"storm_id": "a", "fips": "1", "county_lat": 40.5, "county_lon": -76.0,
         "issue_time": "2020-03-05 00:00", "last_event_utc": "2020-03-05 12:00"},
        {"storm_id": "a", "fips": "3", "county_lat": 40.6, "county_lon": -75.5,
         "issue_time": "2020-03-05 00:00", "last_event_utc": "2020-03-05 12:00"},
    ])  # fmt: skip
    cfg = load_grids()
    out = g.build(panel, store, cfg, post_hours=6, log=lambda *_: None)
    X, ch = out["X"], list(g.CHANNELS)
    assert X.shape == (3, len(ch), 9, 9) and list(out["fips"]) == ["2", "1", "3"]
    assert (out["coverage"] == 1).all() and not np.isnan(X).any()
    t = X[:, ch.index("min_temp_c")]
    for r, (y, x) in enumerate([(40.0, -75.0), (40.5, -76.0), (40.5, -75.5)]):
        assert t[r, 4, 4] == pytest.approx(y - x / 100, abs=1e-4)  # centre cell
        assert t[r, 0, 4] == pytest.approx(y + 1.0 - x / 100, abs=1e-4)  # 4 rows north
    # storm a: forecast window 2020-03-05 00:00 .. 18:00 -> 19 hours of 1 mm; pre 72 hours
    p = X[1, ch.index("total_precip_mm")]
    assert np.allclose(p, 19.0) and np.allclose(X[1, ch.index("pre_precip_72h_mm")], 72.0)
    assert np.allclose(X[0, ch.index("total_precip_mm")], 31.0)  # 03-06 00:00 .. 03-07 06:00


def test_missing_hours_give_nan_and_low_coverage(tmp_path):
    store = _store(tmp_path, [(2020, 3, [4, 5])], calm)  # day 6 never downloaded
    row = {"storm_id": "a", "fips": "1", "county_lat": 40.5, "county_lon": -75.5}
    panel = _panel(
        [{**row, "issue_time": "2020-03-05 12:00", "last_event_utc": "2020-03-06 06:00"}]
    )
    out = g.build(panel, store, load_grids(), post_hours=6, log=lambda *_: None)
    assert 0 < out["coverage"][0] < 1 and np.isnan(out["X"][0]).all()


def test_load_refuses_rows_that_do_not_match_the_panel(tmp_path):
    f = tmp_path / "grids.npz"
    np.savez(f, X=np.zeros((2, 1, 1, 1)), storm_id=np.array(["a", "b"]), fips=np.array(["1", "2"]))
    good = pd.DataFrame({"storm_id": ["a", "b"], "fips": ["1", "2"]})
    assert g.load(f, good)["X"].shape == (2, 1, 1, 1)
    with pytest.raises(RuntimeError, match="do not match"):
        g.load(f, good.iloc[::-1])
