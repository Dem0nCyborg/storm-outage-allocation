"""ERA5 downloader: what to fetch, splitting requests Copernicus rejects as too large, zipped
deliveries, and resuming from the manifest. A fake client stands in for Copernicus."""

import calendar
import zipfile

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from outage.config import Era5Cfg, load_grids
from outage.data import download_era5 as dl

CFG = Era5Cfg(
    dataset="reanalysis-era5-single-levels",
    variables={"2m_temperature": "t2m", "total_precipitation": "tp", "snowfall": "sf"},
    area=(41.0, -75.0, 40.0, -74.0),
    resolution=0.25,
    pre_hours=72,
)


def hours(year, months, days):
    """The hours a CDS request delivers: every valid month x day date, 24 h each."""
    months = [months] if isinstance(months, int) else months
    return pd.DatetimeIndex(
        [pd.Timestamp(year, m, d) + pd.Timedelta(hours=h) for m in months for d in days
         if d <= calendar.monthrange(year, m)[1] for h in range(24)]
    )  # fmt: skip


def write_nc(path, variables, year, month, days, cfg=CFG):
    """`month` may be a list (a multi-month request). Values encode the hour, so cutting by
    month can be checked."""
    import xarray as xr

    n, w, s, e = cfg.area
    lat = np.arange(n, s - 1e-9, -cfg.resolution)  # CDS delivers north to south
    lon = np.arange(w, e + 1e-9, cfg.resolution)
    t = hours(year, month, days)
    val = ((t - pd.Timestamp(year, 1, 1)) / pd.Timedelta(hours=1)).to_numpy("float32")
    data = {v: (("valid_time", "latitude", "longitude"),
                np.broadcast_to(val[:, None, None], (len(t), len(lat), len(lon))).copy())
            for v in variables}  # fmt: skip
    xr.Dataset(data, coords={"valid_time": t, "latitude": lat, "longitude": lon}).to_netcdf(
        path, engine="h5netcdf"
    )


class FakeClient:
    """Rejects requests above `limit` fields as too large; can deliver a zip of two files."""

    def __init__(self, limit=10_000, zipped=False, flaky=0):
        self.limit, self.zipped, self.flaky, self.calls = limit, zipped, flaky, []

    def retrieve(self, dataset, req, target):
        self.calls.append(req)
        if self.flaky:
            self.flaky -= 1
            raise RuntimeError("503 Server Error: temporarily unavailable")
        y, m, days = (
            int(req["year"][0]),
            [int(x) for x in req["month"]],
            [int(d) for d in req["day"]],
        )
        n = len(hours(y, m, days)) * len(req["variable"])
        if n > self.limit:
            raise RuntimeError("403 Client Error: cost limits exceeded. Your request is too large")
        short = [CFG.variables[v] for v in req["variable"]]
        if not self.zipped or len(short) < 2:
            write_nc(target, short, y, m, days)
            return
        a, b = target + ".a.nc", target + ".b.nc"
        write_nc(a, short[:1], y, m, days)
        write_nc(b, short[1:], y, m, days)
        with zipfile.ZipFile(target, "w") as z:
            z.write(a, "data_stream-oper_stepType-instant.nc")
            z.write(b, "data_stream-oper_stepType-accum.nc")


# --------------------------------------------------------------------------- planning
def test_windows_and_days_cover_pre_and_post_hours():
    panel = pd.DataFrame(
        {
            "storm_id": ["s1", "s1", "s2"],
            "issue_time": pd.to_datetime(["2020-03-04 05:00"] * 2 + ["2020-03-30 23:00"]),
            "last_event_utc": pd.to_datetime(["2020-03-05 10:00"] * 2 + ["2020-03-31 20:00"]),
        }
    )
    win = dl.storm_windows(panel, pre_hours=72, post_hours=6)
    assert win.loc["s1", "start"] == pd.Timestamp("2020-03-01 05:00")
    assert win.loc["s2", "end"] == pd.Timestamp("2020-04-01 02:00")  # crosses into April
    days = dl.needed_days(win)
    assert days[0] == pd.Timestamp("2020-03-01") and days[-1] == pd.Timestamp("2020-04-01")
    pieces = dl.plan(days, CFG)
    assert [(p.year, p.month) for p in pieces] == [(2020, 3), (2020, 4)]
    assert pieces[0].days == [1, 2, 3, 4, 5, 27, 28, 29, 30, 31] and pieces[1].days == [1]


def test_request_has_every_hour_and_the_area():
    p = dl.Piece(2021, 7, [3, 4], ["2m_temperature"])
    r = p.request(CFG)
    assert r["time"][0] == "00:00" and len(r["time"]) == 24 and r["day"] == ["03", "04"]
    assert r["area"] == [41.0, -75.0, 40.0, -74.0] and r["data_format"] == "netcdf"
    assert p.fields == 48


def test_split_halves_days_then_variables():
    p = dl.Piece(2021, 7, [1, 2, 3], ["a", "b"])
    assert [q.days for q in p.split()] == [[1], [2, 3]]
    one = dl.Piece(2021, 7, [1], ["a", "b", "c"])
    assert [q.variables for q in one.split()] == [["a"], ["b", "c"]]
    with pytest.raises(ValueError, match="still too large"):
        dl.Piece(2021, 7, [1], ["a"]).split()


def test_config_area_must_be_on_the_grid_and_ordered():
    d = load_grids().era5.model_dump()
    for bad in ({"area": (40.0, -75.0, 41.0, -74.0)}, {"area": (41.1, -75.0, 40.0, -74.0)},
                {"variables": {"a": "x", "b": "x"}}):  # fmt: skip
        with pytest.raises(ValidationError):
            Era5Cfg(**(d | bad))


# --------------------------------------------------------------------------- fetching
def test_too_large_requests_are_split_until_they_fit(tmp_path):
    client = FakeClient(limit=24 * 3 * 2)  # at most 2 days of 3 variables
    piece = dl.Piece(2020, 3, [1, 2, 3, 4, 5], list(CFG.variables))
    man = {}
    failed = dl.fetch(client, piece, CFG, tmp_path, man, log=lambda *_: None)
    assert failed == []
    got = sorted(d for p in man.values() for d in p["days"])
    assert got == [1, 2, 3, 4, 5]  # every day exactly once
    assert all(p["hours"] == 24 * len(p["days"]) for p in man.values())
    assert dl.remaining(piece, man, tmp_path) is None


def test_zipped_delivery_is_unpacked_and_checked(tmp_path):
    client = FakeClient(zipped=True)
    piece = dl.Piece(2020, 3, [1], list(CFG.variables))
    man = {}
    assert dl.fetch(client, piece, CFG, tmp_path, man, log=lambda *_: None) == []
    (entry,) = man.values()
    assert len(entry["files"]) == 2 and all(f.endswith(".nc") for f in entry["files"])
    assert not list(tmp_path.glob("*.zip")) and entry["variables"] == list(CFG.variables)
    assert entry["short_names"] == ["sf", "t2m", "tp"]


def test_transient_errors_are_retried_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    piece = dl.Piece(2020, 3, [1], list(CFG.variables))
    man = {}
    assert dl.fetch(FakeClient(flaky=1), piece, CFG, tmp_path, man, log=lambda *_: None) == []
    man2 = {}
    failed = dl.fetch(FakeClient(flaky=9), piece, CFG, tmp_path / "x", man2, log=lambda *_: None)
    assert [p.key for p in failed] == [piece.key] and man2 == {}


def test_resume_fetches_only_missing_days(tmp_path):
    piece = dl.Piece(2020, 3, [1, 2, 3, 4], list(CFG.variables))
    man = {}
    dl.fetch(FakeClient(), dl.Piece(2020, 3, [1, 2], list(CFG.variables)), CFG, tmp_path, man,
             log=lambda *_: None)  # fmt: skip
    dl.save_manifest(tmp_path, man)
    rest = dl.remaining(piece, dl.load_manifest(tmp_path), tmp_path)
    assert rest.days == [3, 4]
    # a piece whose file was deleted counts as missing again
    (tmp_path / next(iter(man.values()))["files"][0]).unlink()
    assert dl.remaining(piece, man, tmp_path).days == [1, 2, 3, 4]


def test_a_bad_file_stops_the_run_instead_of_retrying(tmp_path, monkeypatch):
    class WrongArea(FakeClient):
        def retrieve(self, dataset, req, target):
            super().retrieve(dataset, req, target)
            write_nc(target, ["t2m", "tp", "sf"], 2020, 3, [1],
                     cfg=CFG.model_copy(update={"area": (42.0, -75.0, 40.0, -74.0)}))  # fmt: skip

    monkeypatch.setattr(dl.time, "sleep", lambda s: pytest.fail("must not retry"))
    client = WrongArea()
    with pytest.raises(ValueError, match="grid"):
        dl.fetch(client, dl.Piece(2020, 3, [1], list(CFG.variables)), CFG, tmp_path, {},
                 log=lambda *_: None)  # fmt: skip
    assert len(client.calls) == 1


def test_wrong_grid_or_hours_are_rejected(tmp_path):
    f = tmp_path / "x.nc"
    write_nc(f, ["t2m", "tp", "sf"], 2020, 3, [1])
    with pytest.raises(ValueError, match="hours"):
        dl.check_files([f], dl.Piece(2020, 3, [1, 2], list(CFG.variables)), CFG)
    other = CFG.model_copy(update={"area": (42.0, -75.0, 40.0, -74.0)})
    with pytest.raises(ValueError, match="grid"):
        dl.check_files([f], dl.Piece(2020, 3, [1], list(CFG.variables)), other)


# --------------------------------------------------------------------------- parallel requests
def test_parallel_run_fetches_every_month_once_and_overlaps(tmp_path):
    import threading
    import time as _t

    calls, active, peak = [], [0], [0]
    lock = threading.Lock()

    class Slow(FakeClient):
        def retrieve(self, dataset, req, target):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                calls.append(req["month"][0])
            _t.sleep(0.2)  # a request waiting in the Copernicus queue
            super().retrieve(dataset, req, target)
            with lock:
                active[0] -= 1

    todo = [dl.Piece(2020, m, [1, 2], list(CFG.variables)) for m in range(1, 9)]
    man = {}
    failed = dl.run_all(todo, CFG, tmp_path, man, workers=4, new_client=Slow, log=lambda m: None)
    assert failed == [] and sorted(calls) == [f"{m:02d}" for m in range(1, 9)]
    assert peak[0] == 4  # four requests really did wait side by side
    assert sorted((p["month"], tuple(p["days"])) for p in man.values()) == [
        (m, (1, 2)) for m in range(1, 9)
    ]
    assert dl.load_manifest(tmp_path) == man  # every finished piece was saved to disk


def test_parallel_run_reports_failures_and_stops_on_a_bad_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)

    class FailsMarch(FakeClient):
        def retrieve(self, dataset, req, target):
            if req["month"] == ["03"]:
                raise RuntimeError("503 Server Error")
            super().retrieve(dataset, req, target)

    todo = [dl.Piece(2020, m, [1], list(CFG.variables)) for m in (2, 3, 4)]
    man = {}
    failed = dl.run_all(todo, CFG, tmp_path, man, workers=2, new_client=FailsMarch,
                        log=lambda m: None)  # fmt: skip
    assert [p.month for p in failed] == [3] and len(man) == 2

    class WrongGrid(FakeClient):
        def retrieve(self, dataset, req, target):
            write_nc(target, ["t2m", "tp", "sf"], 2020, int(req["month"][0]), [1],
                     cfg=CFG.model_copy(update={"area": (42.0, -75.0, 40.0, -74.0)}))  # fmt: skip

    (tmp_path / "b").mkdir()
    with pytest.raises(ValueError, match="grid"):
        dl.run_all(todo, CFG, tmp_path / "b", {}, workers=1, new_client=WrongGrid,
                   log=lambda m: None)  # fmt: skip


def test_queue_full_rejections_wait_and_do_not_count_as_failures(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(dl.time, "sleep", lambda s: slept.append(s))

    class Busy(FakeClient):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def retrieve(self, dataset, req, target):
            if self.n:
                self.n -= 1
                raise RuntimeError(
                    "400 Client Error: The job has been rejected. Maximum number queued requests "
                    "for this dataset has been reached. Please configure your scripts to request "
                    "data sequentially"
                )
            super().retrieve(dataset, req, target)

    piece = dl.Piece(2020, 3, [1], list(CFG.variables))
    man = {}
    assert dl.fetch(Busy(5), piece, CFG, tmp_path, man, log=lambda *_: None) == []
    assert len(man) == 1 and slept == [dl.QUEUE_FULL_WAIT_S] * 5  # waited 5 times, then fetched
    # it gives up eventually, reporting the piece as failed rather than hanging forever
    monkeypatch.setattr(dl, "QUEUE_FULL_MAX_WAITS", 3)
    failed = dl.fetch(Busy(99), piece, CFG, tmp_path / "x", {}, log=lambda *_: None)
    assert [p.key for p in failed] == [piece.key]
    assert dl.DEFAULT_WORKERS == 2  # Copernicus queues 2 ERA5 requests per user


# --------------------------------------------------------------------------- multi-month requests
def _months(year, spec):
    return [dl.Piece(year, m, days, list(CFG.variables)) for m, days in spec]


def test_batches_group_months_of_one_year():
    todo = _months(2020, [(1, [1, 2]), (2, [5]), (3, [30, 31])]) + _months(2021, [(6, [1])])
    b = dl.batches(todo, 12)
    assert [type(x).__name__ for x in b] == ["Batch", "Piece"]  # a lone month stays a Piece
    assert b[0].months == [1, 2, 3] and b[0].days == [1, 2, 5, 30, 31]
    assert b[0].month_days(2) == [1, 2, 5]  # no 30/31 February
    assert b[0].fields == (5 + 3 + 5) * 24 * 3
    r = b[0].request(CFG)
    assert r["month"] == ["01", "02", "03"] and r["day"] == ["01", "02", "05", "30", "31"]
    two = dl.batches(todo[:3], 2)  # 2020-01+02, then 2020-03 alone
    assert [type(x).__name__ for x in two] == ["Batch", "Piece"] and two[0].months == [1, 2]
    assert dl.batches(todo, 1) == todo
    with pytest.raises(ValueError, match="one year"):
        dl.Batch([todo[0], todo[3]])


def test_batch_is_cut_into_months_that_resume_and_load(tmp_path):
    todo = _months(2020, [(1, [30, 31]), (2, [1, 2]), (4, [1])])
    batch = dl.batches(todo, 12)[0]
    man = {}
    client = FakeClient(limit=10**6, zipped=True)
    assert dl.fetch(client, batch, CFG, tmp_path, man, log=lambda *_: None) == []
    assert len(client.calls) == 1  # one request for three months
    assert sorted((p["month"], tuple(p["days"])) for p in man.values()) == [
        (1, (1, 2, 30, 31)), (2, (1, 2)), (4, (1, 2, 30))]  # fmt: skip
    assert all(p["hours"] == 24 * len(p["days"]) for p in man.values())
    assert not list(tmp_path.glob("era5_*to*_?.nc"))  # the batch files are gone
    for p in todo:
        assert dl.remaining(p, man, tmp_path) is None
    from outage.features.grids import Era5Store

    dl.save_manifest(tmp_path, man)
    store = Era5Store(tmp_path)
    w = store.window(pd.Timestamp("2020-01-31 22:00"), pd.Timestamp("2020-02-01 01:00"))
    want = (w.times - pd.Timestamp(2020, 1, 1)) / pd.Timedelta(hours=1)
    assert list(w.times.hour) == [22, 23, 0, 1]
    assert np.allclose(w.data["t2m"][:, 0, 0], want) and np.allclose(w.data["tp"][:, 0, 0], want)


def test_too_large_batch_splits_by_months_then_days(tmp_path):
    todo = _months(2020, [(1, [1, 2, 3]), (2, [1]), (3, [1]), (4, [1])])
    batch = dl.batches(todo, 12)[0]
    client = FakeClient(limit=24 * 3 * 7)  # 7 days of 3 variables
    man = {}
    assert dl.fetch(client, batch, CFG, tmp_path, man, log=lambda *_: None) == []
    months = [tuple(int(m) for m in c["month"]) for c in client.calls]
    assert months[0] == (1, 2, 3, 4) and (1, 2) in months and (3, 4) in months
    for p in todo:
        assert dl.remaining(p, man, tmp_path) is None
