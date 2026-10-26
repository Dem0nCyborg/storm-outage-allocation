"""Phase 1.3a -- parse NOAA Storm Events into one row per (event, county), in UTC.

* Times: NOAA BEGIN/END_DATE_TIME are local *standard* time; CZ_TIMEZONE gives the offset
  (e.g. "EST-5"). UTC = local - offset. In NJ/NY/PA every row is EST-5.
* Zones: many wind/winter events are reported per NWS forecast zone (CZ_TYPE = 'Z'), not per
  county. In NJ/NY/PA every zone lies inside one county and is named after it
  ("EASTERN BERGEN", "KINGS (BROOKLYN)"), so zones are matched to counties by name within the
  state. Any zone that does not match exactly one county raises -- never silently dropped.
* Event types are filtered to `storm_window.event_types` in config/targets.yaml.

Output: data/interim/noaa_events.parquet

Usage:  uv run python -m outage.data.noaa
"""

from __future__ import annotations

import re

import duckdb
import pandas as pd

from outage.config import load_base, load_targets
from outage.paths import COUNTY_REF, NOAA_EVENTS, NOAA_RAW, ensure_dirs

_TZ = re.compile(r"^[A-Z]{3}([+-]\d{1,2})$")
_DAMAGE_MULT = {"K": 1e3, "M": 1e6, "B": 1e9}


def tz_offset_hours(cz_timezone: str) -> int:
    """'EST-5' -> -5. Raises on anything unexpected."""
    m = _TZ.match(str(cz_timezone).strip())
    if not m:
        raise ValueError(f"Unrecognised CZ_TIMEZONE: {cz_timezone!r}")
    return int(m.group(1))


def to_utc(local: pd.Series, cz_timezone: pd.Series) -> pd.Series:
    """NOAA local timestamp strings like '04-AUG-20 13:05:00' -> naive UTC timestamps."""
    t = pd.to_datetime(local, format="%d-%b-%y %H:%M:%S")
    offset = cz_timezone.map(tz_offset_hours)
    return t - pd.to_timedelta(offset, unit="h")


def parse_damage(s: pd.Series) -> pd.Series:
    """'10.00K' -> 10000.0, '1.5M' -> 1.5e6, blank -> NaN."""
    s = s.fillna("").astype(str).str.strip().str.upper()
    num = pd.to_numeric(s.str.rstrip("KMB"), errors="coerce")
    mult = s.str[-1:].map(_DAMAGE_MULT).fillna(1.0)
    return num * mult


def match_zones(zones: pd.DataFrame, counties: pd.DataFrame) -> pd.DataFrame:
    """zones: state_fips, zone, zone_name. counties: fips, state_fips, name.
    Returns zones with a `fips` column; raises if any zone matches 0 or >1 counties."""
    out, bad = [], []
    for row in zones.itertuples(index=False):
        cands = counties[counties["state_fips"] == row.state_fips]
        hits = [
            f
            for f, n in zip(cands["fips"], cands["name"], strict=True)
            if re.search(r"\b" + re.escape(n.upper()) + r"\b", row.zone_name.upper())
        ]
        if len(hits) != 1:
            bad.append((row.state_fips, row.zone, row.zone_name, hits))
        else:
            out.append(hits[0])
    if bad:
        raise ValueError(f"NWS zones that do not map to exactly one county: {bad}")
    return zones.assign(fips=out)


def load_raw(state_fips: list[str], event_types: list[str]) -> pd.DataFrame:
    src = (NOAA_RAW / "StormEvents_details-*.csv.gz").as_posix()
    states = ", ".join(f"'{s}'" for s in state_fips)
    types = ", ".join("'" + t.replace("'", "''") + "'" for t in event_types)
    return duckdb.sql(
        f"""
        SELECT EVENT_ID, EPISODE_ID, EVENT_TYPE, STATE_FIPS, CZ_TYPE, CZ_FIPS, CZ_NAME,
               CZ_TIMEZONE, BEGIN_DATE_TIME, END_DATE_TIME, MAGNITUDE, MAGNITUDE_TYPE,
               DAMAGE_PROPERTY, BEGIN_LAT, BEGIN_LON
        FROM read_csv('{src}', union_by_name = true, all_varchar = true)
        WHERE lpad(STATE_FIPS, 2, '0') IN ({states}) AND EVENT_TYPE IN ({types})
        """
    ).df()


def build_events(raw: pd.DataFrame, counties: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "event_id": raw["EVENT_ID"].astype("int64"),
            "episode_id": raw["EPISODE_ID"].astype("int64"),
            "event_type": raw["EVENT_TYPE"],
            "state_fips": raw["STATE_FIPS"].str.zfill(2),
            "cz_type": raw["CZ_TYPE"],
            "cz_fips": raw["CZ_FIPS"].str.zfill(3),
            "cz_name": raw["CZ_NAME"].str.upper(),
            "begin_utc": to_utc(raw["BEGIN_DATE_TIME"], raw["CZ_TIMEZONE"]),
            "end_utc": to_utc(raw["END_DATE_TIME"], raw["CZ_TIMEZONE"]),
            "magnitude": pd.to_numeric(raw["MAGNITUDE"], errors="coerce"),
            "magnitude_type": raw["MAGNITUDE_TYPE"],
            "damage_property_usd": parse_damage(raw["DAMAGE_PROPERTY"]),
            "lat": pd.to_numeric(raw["BEGIN_LAT"], errors="coerce"),
            "lon": pd.to_numeric(raw["BEGIN_LON"], errors="coerce"),
        }
    )
    is_c = df["cz_type"] == "C"
    df["fips"] = pd.NA
    df.loc[is_c, "fips"] = df.loc[is_c, "state_fips"] + df.loc[is_c, "cz_fips"]

    zones = (
        df.loc[df["cz_type"] == "Z", ["state_fips", "cz_fips", "cz_name"]]
        .drop_duplicates()
        .rename(columns={"cz_fips": "zone", "cz_name": "zone_name"})
    )
    zmap = match_zones(zones, counties)
    df = df.merge(
        zmap.rename(columns={"zone": "cz_fips", "zone_name": "cz_name", "fips": "zone_fips"}),
        on=["state_fips", "cz_fips", "cz_name"],
        how="left",
    )
    df["fips"] = df["fips"].fillna(df["zone_fips"])
    df = df.drop(columns="zone_fips")

    unknown = sorted(set(df["fips"]) - set(counties["fips"]))
    if unknown:
        raise ValueError(f"NOAA county FIPS not in the study county list: {unknown}")
    bad_order = df["end_utc"] < df["begin_utc"]
    if bad_order.any():
        raise ValueError(f"{bad_order.sum()} NOAA events end before they begin")
    # One event can name the same county twice via two zones (e.g. EASTERN + WESTERN BERGEN are
    # separate events, but keep each event once per county).
    df = df.drop_duplicates(["event_id", "fips"])
    return df.sort_values(["begin_utc", "event_id"]).reset_index(drop=True)


def main() -> None:
    base, targets = load_base(), load_targets()
    ensure_dirs()
    counties = pd.read_parquet(COUNTY_REF)[["fips", "state_fips", "name"]]
    raw = load_raw(base.study.state_fips, targets.storm_window.event_types)
    ev = build_events(raw, counties)
    ev = ev[ev["begin_utc"].dt.year.isin(base.study.years)]
    ev.to_parquet(NOAA_EVENTS, index=False)
    print(f"noaa: {len(ev):,} event-county rows, {ev.event_id.nunique():,} events -> {NOAA_EVENTS}")
    print(ev.groupby("event_type").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
