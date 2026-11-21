"""ERA5 hourly reanalysis over the study area, for the Phase 3 CNN's weather grids.
Settings: ``config/grids.yaml``. Credentials: ``~/.cdsapirc`` (Copernicus Climate Data Store
account; the ERA5 licence must be accepted once on the dataset's Download tab).

Only the hours the panel uses are fetched: for every storm, ``[issue_time - pre_hours,
last event + post_event_hours]`` (the ``fc_*`` features' window plus the pre-storm days), rounded
out to whole UTC days, all 24 hours, every variable, over the ``area`` box.

Requests are as large as Copernicus accepts, because its queue, not the transfer, is the slow
part (hours per request when it is busy). The default asks for a whole year at once: the needed
months of that year, each for the days needed in any of them (CDS requests are month x day grids,
so this fetches ~30% extra days). The delivered files are cut into one set per month, so the
manifest, resuming and the patch builder all work month by month.

Copernicus limits request size without publishing the limit (smaller for netCDF than GRIB). A
request rejected as too large is split in half: by months first, then for a single month by its
needed days, then by variables. Each finished month is recorded in
``data/raw/era5/manifest.json`` with its files, so the download is resumable: rerun the same
command after any interruption.

Copernicus allows a user only a couple of queued ERA5 requests (2 per dataset in late 2026);
extra requests are rejected with "Maximum number queued requests". Two requests run at a time by
default, and on that rejection, e.g. from a request left in the queue by an earlier run, the
downloader waits and tries again instead of counting it as a failure. Queued requests can be seen
and deleted at cds.climate.copernicus.eu -> Your requests.

Usage:
    python -m outage.data.download_era5 --plan    # months, days and request sizes; fetches nothing
    python -m outage.data.download_era5 --test    # one small month: checks login and file format
    python -m outage.data.download_era5           # everything (hours; run overnight)
    python -m outage.data.download_era5 --months-per-request 1   # one month per request
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from outage import paths
from outage.config import Era5Cfg, load_grids, load_targets

MANIFEST = "manifest.json"
DEFAULT_WORKERS = 2  # Copernicus queues at most 2 ERA5 requests per user (rejects a third)
DEFAULT_MONTHS = 12  # months per request: a whole year, split if Copernicus says it is too big
QUEUE_FULL = ("maximum number queued requests", "request data sequentially")
QUEUE_FULL_WAIT_S = 120  # wait this long when the queue is full, then try again
QUEUE_FULL_MAX_WAITS = 90  # ...for up to 3 hours before giving up on the piece
_LOCK = threading.Lock()  # manifest writes and log lines from parallel requests
TOO_LARGE = ("too large", "cost limit", "limits exceeded", "reduce your selection")
RETRIES = 3


@dataclass
class Piece:
    """One request: some days of one month, some variables."""

    year: int
    month: int
    days: list[int]
    variables: list[str]  # CDS request names
    files: list[str] = field(default_factory=list)  # filled in once downloaded

    @property
    def key(self) -> str:
        tag = hashlib.sha1(json.dumps([self.days, sorted(self.variables)]).encode()).hexdigest()[:8]
        return f"{self.year}-{self.month:02d}_{len(self.days)}d_{len(self.variables)}v_{tag}"

    @property
    def label(self) -> str:
        return f"{self.year}-{self.month:02d}"

    @property
    def fields(self) -> int:
        return len(self.days) * 24 * len(self.variables)

    def request(self, cfg: Era5Cfg) -> dict:
        return {
            "product_type": ["reanalysis"],
            "variable": list(self.variables),
            "year": [f"{self.year}"],
            "month": [f"{self.month:02d}"],
            "day": [f"{d:02d}" for d in self.days],
            "time": [f"{h:02d}:00" for h in range(24)],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": list(cfg.area),
        }

    def split(self) -> list[Piece]:
        """Two smaller pieces: halve the days, or the variables when only one day is left."""
        if len(self.days) > 1:
            h = len(self.days) // 2
            parts = [self.days[:h], self.days[h:]]
            return [Piece(self.year, self.month, d, list(self.variables)) for d in parts]
        if len(self.variables) > 1:
            h = len(self.variables) // 2
            parts = [self.variables[:h], self.variables[h:]]
            return [Piece(self.year, self.month, list(self.days), v) for v in parts]
        raise ValueError(f"{self.key}: one day of one variable is still too large")


@dataclass
class Batch:
    """One request for several months of one year: each of those months for the days needed in
    any of them (a CDS request is a month x day grid). Cut into one Piece per month on arrival."""

    parts: list[Piece]  # one per month, same year and variables, with that month's needed days

    def __post_init__(self):
        if len({(p.year, tuple(p.variables)) for p in self.parts}) != 1:
            raise ValueError("a batch is one year and one set of variables")

    @property
    def year(self) -> int:
        return self.parts[0].year

    @property
    def months(self) -> list[int]:
        return [p.month for p in self.parts]

    @property
    def variables(self) -> list[str]:
        return self.parts[0].variables

    @property
    def days(self) -> list[int]:
        return sorted(set().union(*(p.days for p in self.parts)))

    def month_days(self, month: int) -> list[int]:
        """The days a request delivers for `month` (CDS skips dates like 31 June)."""
        last = calendar.monthrange(self.year, month)[1]
        return [d for d in self.days if d <= last]

    @property
    def key(self) -> str:
        tag = hashlib.sha1(json.dumps([self.months, self.days, sorted(self.variables)]).encode())
        m = self.months
        return f"{self.year}-{m[0]:02d}to{m[-1]:02d}_{len(m)}m_{len(self.variables)}v_" + (
            tag.hexdigest()[:8]
        )

    @property
    def label(self) -> str:
        return f"{self.year}-{self.months[0]:02d}..{self.months[-1]:02d}"

    @property
    def fields(self) -> int:
        return sum(len(self.month_days(m)) for m in self.months) * 24 * len(self.variables)

    def request(self, cfg: Era5Cfg) -> dict:
        r = self.parts[0].request(cfg)
        r["month"] = [f"{m:02d}" for m in self.months]
        r["day"] = [f"{d:02d}" for d in self.days]
        return r

    def split(self) -> list[Batch | Piece]:
        """Halve the months; a single month becomes its own Piece (needed days only)."""
        if len(self.parts) == 1:
            return [self.parts[0]]
        h = len(self.parts) // 2
        return [Batch(ps) if len(ps) > 1 else ps[0] for ps in (self.parts[:h], self.parts[h:])]


def batches(todo: list[Piece], months_per_request: int) -> list[Batch | Piece]:
    """Group month pieces of the same year into requests of up to `months_per_request` months."""
    if months_per_request <= 1:
        return list(todo)
    by_year: dict[int, list[Piece]] = {}
    for p in todo:
        by_year.setdefault(p.year, []).append(p)
    out: list[Batch | Piece] = []
    for _, ps in sorted(by_year.items()):
        for i in range(0, len(ps), months_per_request):
            chunk = ps[i : i + months_per_request]
            out.append(Batch(chunk) if len(chunk) > 1 else chunk[0])
    return out


# --------------------------------------------------------------------------- what to fetch
def storm_windows(panel: pd.DataFrame, pre_hours: int, post_hours: int) -> pd.DataFrame:
    """One row per storm: start = issue_time - pre_hours, end = last event + post_hours."""
    st = panel.groupby("storm_id").agg(
        issue_time=("issue_time", "first"), last_event_utc=("last_event_utc", "first")
    )
    return pd.DataFrame(
        {
            "start": st["issue_time"] - pd.Timedelta(hours=pre_hours),
            "end": st["last_event_utc"] + pd.Timedelta(hours=post_hours),
        }
    )


def needed_days(windows: pd.DataFrame) -> list[pd.Timestamp]:
    """Every UTC day touched by any window, sorted."""
    days: set[pd.Timestamp] = set()
    for s, e in zip(windows["start"], windows["end"], strict=True):
        days.update(pd.date_range(s.floor("D"), e.floor("D"), freq="D"))
    return sorted(days)


def plan(days: list[pd.Timestamp], cfg: Era5Cfg) -> list[Piece]:
    """One piece per month: that month's needed days, every variable."""
    by_month: dict[tuple[int, int], list[int]] = {}
    for d in days:
        by_month.setdefault((d.year, d.month), []).append(d.day)
    return [Piece(y, m, sorted(ds), list(cfg.variables)) for (y, m), ds in sorted(by_month.items())]


# --------------------------------------------------------------------------- manifest
def load_manifest(root: Path) -> dict:
    f = root / MANIFEST
    return json.loads(f.read_text()) if f.exists() else {}


def save_manifest(root: Path, man: dict) -> None:
    tmp = root / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    tmp.replace(root / MANIFEST)


def covered(man: dict, root: Path, year: int, month: int) -> dict[str, set[int]]:
    """{CDS variable: days already downloaded} for one month, from pieces whose files exist."""
    out: dict[str, set[int]] = {}
    for p in man.values():
        if (
            p["year"] == year
            and p["month"] == month
            and all((root / f).exists() for f in p["files"])
        ):
            for v in p["variables"]:
                out.setdefault(v, set()).update(p["days"])
    return out


def remaining(piece: Piece, man: dict, root: Path) -> Piece | None:
    """The part of a month's piece not downloaded yet (all variables for the missing days)."""
    cov = covered(man, root, piece.year, piece.month)
    missing = sorted(d for d in piece.days if any(d not in cov.get(v, ()) for v in piece.variables))
    return Piece(piece.year, piece.month, missing, list(piece.variables)) if missing else None


# --------------------------------------------------------------------------- fetching
def unpack(target: Path) -> list[Path]:
    """CDS may deliver a zip of several netCDF files (e.g. instantaneous and accumulated
    variables apart). Extract them next to the target; return the netCDF files."""
    if not zipfile.is_zipfile(target):
        return [target]
    out = []
    with zipfile.ZipFile(target) as z:
        for i, name in enumerate(n for n in z.namelist() if n.endswith(".nc")):
            dest = target.with_name(f"{target.stem}_{i}.nc")
            dest.write_bytes(z.read(name))
            out.append(dest)
    target.unlink()
    if not out:
        raise ValueError(f"{target.name}: zip without netCDF files")
    return out


def split_by_month(files: list[Path], batch: Batch) -> dict[int, tuple[Piece, list[Path]]]:
    """Cut a batch's files into one set per month (named after that month's Piece, so they look
    like a one-month download). Removes the batch files. Returns {month: (piece, files)}."""
    import xarray as xr

    out: dict[int, tuple[Piece, list[Path]]] = {}
    for m in batch.months:
        piece = Piece(batch.year, m, batch.month_days(m), list(batch.variables))
        out[m] = (piece, [])
    for i, f in enumerate(files):
        with xr.open_dataset(f, engine="h5netcdf") as ds:
            tname = "valid_time" if "valid_time" in ds.coords else "time"
            times = pd.to_datetime(ds[tname].values)
            ds = ds.load()
        for v in ds.variables:
            ds[v].encoding = {}
        enc = {v: {"zlib": True, "complevel": 4, "shuffle": True} for v in ds.data_vars}
        for m, (piece, mfiles) in out.items():
            sel = (times.year == batch.year) & (times.month == m)
            dest = f.with_name(f"era5_{piece.key}_{i}.nc")
            ds.isel({tname: sel.nonzero()[0]}).to_netcdf(dest, engine="h5netcdf", encoding=enc)
            mfiles.append(dest)
    for f in files:
        f.unlink()
    return out


def check_files(files: list[Path], piece: Piece, cfg: Era5Cfg) -> dict:
    """Open the files and confirm variables, grid and hours. Returns a short summary."""
    import xarray as xr

    n, w, s, e = cfg.area
    n_lat = round((n - s) / cfg.resolution) + 1
    n_lon = round((e - w) / cfg.resolution) + 1
    want = {cfg.variables[v] for v in piece.variables}
    seen, times, shapes = set(), set(), set()
    for f in files:
        with xr.open_dataset(f, engine="h5netcdf") as ds:
            tname = "valid_time" if "valid_time" in ds.coords else "time"
            times.update(pd.to_datetime(ds[tname].values))
            for v in ds.data_vars:
                if v in want:
                    seen.add(v)
                    shapes.add((ds.sizes["latitude"], ds.sizes["longitude"]))
    if seen != want:
        raise ValueError(f"{piece.key}: expected variables {sorted(want)}, got {sorted(seen)}")
    if shapes != {(n_lat, n_lon)}:
        raise ValueError(f"{piece.key}: grid {shapes}, expected {(n_lat, n_lon)}")
    if len(times) != 24 * len(piece.days):
        raise ValueError(f"{piece.key}: {len(times)} hours, expected {24 * len(piece.days)}")
    return {"short_names": sorted(seen), "grid": [n_lat, n_lon], "hours": len(times)}


def is_too_large(err: Exception) -> bool:
    msg = str(err).lower()
    return any(t in msg for t in TOO_LARGE)


def is_queue_full(err: Exception) -> bool:
    msg = str(err).lower()
    return any(t in msg for t in QUEUE_FULL)


def retrieve(client, p: Piece, cfg: Era5Cfg, target: Path, log=print) -> str:
    """One CDS request with retries for transient (network / server) errors, and patient waiting
    while Copernicus says this user's queue is full (that does not count as an attempt).
    Returns "ok", "too_large" or "failed"."""
    attempt, waits = 1, 0
    while True:
        try:
            client.retrieve(cfg.dataset, p.request(cfg), str(target))
            return "ok"
        except Exception as err:  # noqa: BLE001 -- the CDS client raises plain HTTP errors
            if is_too_large(err):
                return "too_large"
            if is_queue_full(err) and waits < QUEUE_FULL_MAX_WAITS:
                waits += 1
                if waits == 1 or waits % 10 == 0:
                    mins = QUEUE_FULL_WAIT_S // 60
                    log(f"  {p.key}: Copernicus queue full (an earlier request is still queued); "
                        f"waiting {mins} min and retrying (wait {waits})")  # fmt: skip
                time.sleep(QUEUE_FULL_WAIT_S)
                continue
            log(f"  {p.key} failed (attempt {attempt}/{RETRIES}): {str(err)[:300]}")
            if attempt >= RETRIES:
                return "failed"
            time.sleep(30 * attempt)
            attempt += 1


def _record(root: Path, man: dict, p: Piece, files: list[Path], summary: dict) -> None:
    p.files = [f.name for f in files]
    with _LOCK:
        man[p.key] = {"year": p.year, "month": p.month, "days": p.days,
                      "variables": p.variables, "files": p.files, **summary}  # fmt: skip
        save_manifest(root, man)


def fetch(client, piece: Piece | Batch, cfg: Era5Cfg, root: Path, man: dict,
          log=print) -> list[Piece | Batch]:  # fmt: skip
    """Download one piece or batch, splitting it while Copernicus says it is too large. Records
    every finished month in the manifest; returns requests that kept failing for other reasons.

    Only the request itself is retried. A delivered file that does not open or does not hold
    the expected variables, grid and hours raises at once: that is a format problem every month
    would share, so the run stops instead of fetching the rest."""
    queue, failed = [piece], []
    while queue:
        p = queue.pop(0)
        target = root / f"era5_{p.key}.nc"
        span = f"{len(p.months)} months x " if isinstance(p, Batch) else ""
        log(f"  request {p.key}: {span}{len(p.days)} days x 24 h x {len(p.variables)} vars "
            f"= {p.fields:,} fields")  # fmt: skip
        t0 = time.time()
        status = retrieve(client, p, cfg, target, log)
        if status == "too_large":
            halves = p.split()
            log(f"  {p.key} too large for one request; splitting into {len(halves)}")
            queue[:0] = halves
            continue
        if status == "failed":
            failed.append(p)
            continue
        files = unpack(target)
        if isinstance(p, Batch):
            months = split_by_month(files, p)
            checked = [(mp, fs, check_files(fs, mp, cfg)) for mp, fs in months.values()]
        else:
            checked = [(p, files, check_files(files, p, cfg))]
        for mp, fs, summary in checked:
            _record(root, man, mp, fs, summary)
        mb = sum(f.stat().st_size for _, fs, _ in checked for f in fs) / 1e6
        log(f"  done {p.key}: {mb:.1f} MB in {(time.time() - t0) / 60:.0f} min")
    return failed


def run_all(todo: list[Piece | Batch], cfg: Era5Cfg, root: Path, man: dict, workers: int,
            new_client, log=print) -> list[Piece | Batch]:  # fmt: skip
    """Fetch every request, up to `workers` at a time (each with its own client). Returns the
    ones that failed; re-raises the first format error after stopping the other workers from
    starting new requests. Daemon threads, so Ctrl-C ends the run at once."""
    queue = list(todo)
    failed: list[Piece | Batch] = []
    errors: list[BaseException] = []
    done = [0]
    t0 = time.time()

    def say(msg):
        with _LOCK:
            print(msg, flush=True) if log is print else log(msg)

    def worker():
        client = new_client()
        while True:
            with _LOCK:
                if not queue or errors:
                    return
                p = queue.pop(0)
            tag = p.label
            try:
                bad = fetch(
                    client, p, cfg, root, man, log=lambda m, t=tag: say(f"[{t}] {m.strip()}")
                )
            except BaseException as err:  # noqa: BLE001 -- surfaced in the main thread
                with _LOCK:
                    errors.append(err)
                return
            with _LOCK:
                failed.extend(bad)
                done[0] += 1
                n = done[0]
            say(f"== {n}/{len(todo)} requests finished ({(time.time() - t0) / 60:.0f} min so far)")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(workers, len(todo)))]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(timeout=1.0)
    if errors:
        raise errors[0]
    return failed


def make_client():
    try:
        import cdsapi

        return cdsapi.Client()
    except Exception as err:  # noqa: BLE001
        sys.exit(
            f"Could not set up the Copernicus client ({err}).\n"
            "Create ~/.cdsapirc with your token (see docs/decisions.md, Phase 3 CNN entry)."
        )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--plan", action="store_true", help="print the plan; fetch nothing")
    g.add_argument("--test", action="store_true", help="fetch the smallest month only")
    ap.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"parallel requests (default {DEFAULT_WORKERS}; Copernicus rejects more for ERA5)",
    )  # fmt: skip
    ap.add_argument(
        "--months-per-request", type=int, default=DEFAULT_MONTHS,
        help=f"months of one year per request (default {DEFAULT_MONTHS}; 1 = month by month)",
    )  # fmt: skip
    a = ap.parse_args(argv)
    if a.workers < 1:
        ap.error("--workers must be at least 1")

    cfg, targets = load_grids().era5, load_targets()
    panel = pd.read_parquet(paths.PANEL)
    win = storm_windows(panel, cfg.pre_hours, targets.weather.post_event_hours)
    days = needed_days(win)
    pieces = plan(days, cfg)
    root = paths.ERA5_DIR
    root.mkdir(parents=True, exist_ok=True)
    man = load_manifest(root)
    months = [r for p in pieces if (r := remaining(p, man, root)) is not None]
    todo = batches(months, a.months_per_request)
    fields = sum(p.fields for p in todo)
    print(f"ERA5: {len(days):,} days in {len(pieces)} months needed for {len(win):,} storms; "
          f"{len(pieces) - len(months)} months already done, {len(months)} to fetch in "
          f"{len(todo)} requests ({fields:,} fields over a {cfg.area} box).")  # fmt: skip
    if a.plan:
        for p in todo:
            print(f"  {p.label}: {len(p.days):2d} days, {p.fields:,} fields")
        return
    if not todo:
        print("Nothing to fetch.")
        return
    if a.test:
        todo = [min(months, key=lambda p: (len(p.days), p.year, p.month))]
        print(f"--test: fetching {todo[0].label} only.")
    make_client()  # fail early, before any thread starts, if ~/.cdsapirc is missing
    before = set(man)
    if a.workers > 1:
        print(f"Sending up to {a.workers} requests at once (Copernicus may reject the extras).")
    try:
        failed = run_all(todo, cfg, root, man, a.workers, make_client)
    except KeyboardInterrupt:
        print("\nStopped. Finished months are saved; run the same command to continue.")
        sys.exit(130)
    if failed:
        print(f"\n{len(failed)} piece(s) failed; rerun the same command to retry them:")
        for p in failed:
            print(f"  {p.key}")
        sys.exit(1)
    done = load_manifest(root)
    new = {k: done[k] for k in sorted(set(done) - before)}
    if a.test:
        print("\nTest download OK. What arrived:")
        print(json.dumps(new, indent=1))
        return
    print(f"\nAll requested ERA5 data is in {root} ({len(done)} months).")


if __name__ == "__main__":
    main()
