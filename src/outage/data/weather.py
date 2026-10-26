"""Phase 1.6 -- hourly weather per county from the Open-Meteo Historical (reanalysis) API.

Run this on a machine with normal internet (it is the only Phase 1 step that needs the
network):

    make weather            # or: uv run python -m outage.data.weather

What it fetches: for every county, only the days around its storms
([issue_time - FETCH_BEFORE, last event end + FETCH_AFTER]), merged into ranges, at the county's
representative point. The ranges are wider than the features need, so small changes to the
storm definition don't trigger a re-download.

Cache: data/raw/weather/open_meteo/{fips}.parquet (hourly, UTC). Days already cached are never
fetched again, so the script is safe to stop and re-run at any time.

Rate limits (free tier): 600 calls/min, 5,000/hour, 10,000/day, where a request costs
max(1, days/14 x variables/10) calls. A full run is ~8,000 calls, so it paces itself and
takes roughly two hours. If the daily limit is hit it stops; run it again the next day.
"""

from __future__ import annotations

import argparse
import time
from collections import deque

import pandas as pd
import requests

from outage.paths import COUNTY_REF, STORM_COUNTIES, STORMS, WEATHER_CACHE_DIR, ensure_dirs

API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m",
    "precipitation",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
    "surface_pressure",
    "soil_moisture_0_to_7cm",
]
FETCH_BEFORE = pd.Timedelta(hours=72)  # pre-storm trend features need 24-48h before issue time
FETCH_AFTER = pd.Timedelta(hours=24)
MERGE_GAP_DAYS = 14  # merge ranges closer than this: fewer, cheaper requests
CALLS_PER_MIN = 450  # stay under 600
CALLS_PER_HOUR = 4600  # stay under 5,000


def request_cost(n_days: int, n_vars: int = len(HOURLY_VARS)) -> float:
    return max(1.0, n_days / 14 * n_vars / 10)


def needed_days(sc: pd.DataFrame, storms: pd.DataFrame) -> dict[str, set[pd.Timestamp]]:
    last = sc["storm_id"].map(storms.set_index("storm_id")["last_event_utc"])
    a = (sc["issue_time"] - FETCH_BEFORE).dt.floor("D")
    b = (last + FETCH_AFTER).dt.floor("D")
    out: dict[str, set[pd.Timestamp]] = {}
    for f, s, e in zip(sc["fips"], a, b, strict=True):
        out.setdefault(f, set()).update(pd.date_range(s, e, freq="D"))
    return out


def cached_days(fips: str) -> set[pd.Timestamp]:
    p = WEATHER_CACHE_DIR / f"{fips}.parquet"
    if not p.exists():
        return set()
    ts = pd.read_parquet(p, columns=["time"])["time"]
    counts = ts.dt.floor("D").value_counts()
    return set(counts[counts == 24].index)  # only complete days count as cached


def merge_ranges(days: set[pd.Timestamp], gap_days: int = MERGE_GAP_DAYS):
    """Sorted days -> [(start, end)] ranges, bridging gaps shorter than gap_days."""
    out: list[list[pd.Timestamp]] = []
    for d in sorted(days):
        if out and (d - out[-1][1]).days <= gap_days:
            out[-1][1] = d
        else:
            out.append([d, d])
    return [(a, b) for a, b in out]


class Pacer:
    """Sliding-window budget for the per-minute and per-hour limits."""

    def __init__(self):
        self.log: deque[tuple[float, float]] = deque()

    def _used(self, window_s: float) -> float:
        now = time.time()
        return sum(c for t, c in self.log if now - t < window_s)

    def wait(self, cost: float) -> None:
        while True:
            now = time.time()
            while self.log and now - self.log[0][0] > 3600:
                self.log.popleft()
            if self._used(60) + cost <= CALLS_PER_MIN and self._used(3600) + cost <= CALLS_PER_HOUR:
                self.log.append((now, cost))
                return
            time.sleep(5)


_SESSION = requests.Session()  # keep-alive: avoids a fresh TLS handshake per request


class FetchFailed(Exception):
    pass


def fetch(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """One Open-Meteo request. Retries timeouts, dropped connections, 5xx and garbled replies;
    raises FetchFailed if it still fails after several tries (the caller skips and moves on)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "GMT",
        "wind_speed_unit": "kn",  # NOAA wind magnitudes are in knots
    }
    for attempt in range(6):
        wait = min(30 * 2**attempt, 600)
        try:
            r = _SESSION.get(API, params=params, timeout=(15, 90))
        except requests.exceptions.RequestException as e:  # timeout, dropped connection, ...
            print(f"  network error ({type(e).__name__}) -- retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 429:
            reason = r.text[:200]
            if "Daily" in reason:
                raise SystemExit(
                    "Open-Meteo daily limit reached. Re-run tomorrow; progress is kept."
                )
            wait = 3600 if "Hourly" in reason else 60
            print(f"  429: {reason!r} -- sleeping {wait}s")
            time.sleep(wait)
            continue
        try:
            r.raise_for_status()
            df = pd.DataFrame(r.json()["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            if df.empty or set(HOURLY_VARS) - set(df.columns):
                raise ValueError("reply is missing hourly variables")
            return df
        except (requests.exceptions.RequestException, ValueError, KeyError) as e:
            print(f"  bad reply (HTTP {r.status_code}, {type(e).__name__}) -- retrying in {wait}s")
            time.sleep(wait)
    raise FetchFailed(f"{start.date()}..{end.date()} at ({lat}, {lon})")


def append_cache(fips: str, new: pd.DataFrame) -> None:
    p = WEATHER_CACHE_DIR / f"{fips}.parquet"
    if p.exists():
        new = pd.concat([pd.read_parquet(p), new])
    new = new.drop_duplicates("time", keep="last").sort_values("time")
    tmp = p.with_suffix(".tmp")
    new.to_parquet(tmp, index=False)
    tmp.replace(p)


def plan() -> list[tuple[str, float, float, pd.Timestamp, pd.Timestamp]]:
    sc = pd.read_parquet(STORM_COUNTIES)
    storms = pd.read_parquet(STORMS)
    ref = pd.read_parquet(COUNTY_REF).set_index("fips")
    jobs = []
    for fips, days in sorted(needed_days(sc, storms).items()):
        todo = days - cached_days(fips)
        for a, b in merge_ranges(todo):
            jobs.append((fips, ref.at[fips, "lat"], ref.at[fips, "lon"], a, b))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="show the plan and cost, fetch nothing")
    ap.add_argument("--max-requests", type=int, default=None, help="stop after N requests")
    args = ap.parse_args()
    ensure_dirs()

    jobs = plan()
    cost = sum(request_cost((b - a).days + 1) for *_, a, b in jobs)
    print(f"weather: {len(jobs):,} requests to make, ~{cost:,.0f} API calls "
          f"(~{cost / CALLS_PER_HOUR * 60:.0f} min at the hourly limit)")  # fmt: skip
    if args.dry_run or not jobs:
        return

    pacer = Pacer()
    t0 = time.time()
    failed: list[str] = []
    for i, (fips, lat, lon, a, b) in enumerate(jobs[: args.max_requests], 1):
        c = request_cost((b - a).days + 1)
        pacer.wait(c)
        try:
            append_cache(fips, fetch(lat, lon, a, b))
        except FetchFailed as e:
            failed.append(fips)
            print(f"  giving up for now on {fips} {e} -- will be retried on the next run")
        if i % 50 == 0 or i == len(jobs):
            el = (time.time() - t0) / 60
            print(f"  {i:,}/{len(jobs):,} requests done ({el:.0f} min)")
    if failed:
        print(f"weather: {len(failed)} requests failed. Run `make weather` again to fill them.")
    else:
        print(f"weather: done. Cache in {WEATHER_CACHE_DIR}")


if __name__ == "__main__":
    main()
