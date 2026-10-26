"""Phase 1.8 -- assemble the modeling panel: one row per (storm, county), features + labels.

Excluded rows (coverage flags, or no weather) are dropped from the panel and tallied in
data/processed/exclusions.csv -- that tally goes in the report.

Output: data/processed/panel.parquet, data/processed/exclusions.csv

Usage:  uv run python -m outage.data.panel [--allow-missing-weather]
"""

from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd

from outage.config import load_base, load_targets
from outage.data.coverage import FLAGS
from outage.data.labels import SLOT, load_county_series
from outage.features import build as fb
from outage.paths import (
    COUNTY_REF,
    COVERAGE_FLAGS,
    EXCLUSIONS,
    LABELS,
    PANEL,
    STORM_COUNTIES,
    STORMS,
    WEATHER_CACHE_DIR,
    ensure_dirs,
)

LABEL_COLS = [
    "peak_customers_out",
    "peak_frac",
    "peak_time",
    "customer_hours_lost",
    "customer_hours_frac",
    "peak_sustained_1h",
    "peak_sustained_1h_frac",
    "peak_spiky",
    "restoration_hours",
    "restoration_censored",
    "restoration_stale",
    "restoration_usable",
]


def load_weather(fips: str) -> pd.DataFrame | None:
    p = WEATHER_CACHE_DIR / f"{fips}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p).set_index("time").sort_index()


def build(allow_missing_weather: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    base, targets = load_base(), load_targets()
    t0 = pd.Timestamp(f"{min(base.study.years)}-01-01")
    post = pd.Timedelta(hours=targets.weather.post_event_hours)

    sc = pd.read_parquet(STORM_COUNTIES)
    sc = sc[~sc["empty_window"]].drop(columns="empty_window")
    storms = pd.read_parquet(STORMS)
    lab = pd.read_parquet(LABELS)
    flags = pd.read_parquet(COVERAGE_FLAGS)
    ref = pd.read_parquet(COUNTY_REF)
    customers = ref.set_index("fips")["total_customers"]

    df = (
        sc.merge(lab, on=["storm_id", "fips"], how="left", validate="1:1")
        .merge(flags, on=["storm_id", "fips"], how="left", validate="1:1")
        .merge(
            storms[["storm_id", "first_event_utc", "last_event_utc", "dominant_type"]],
            on="storm_id",
            how="left",
        )
    )
    df["fc_end"] = df["last_event_utc"] + post

    # -------- history (grid, strictly before issue_time) + weather, county by county
    con = duckdb.connect()
    hist_rows, wx_rows = [], []
    for fips, g in df.groupby("fips"):
        vals = load_county_series(con, fips, t0)
        wx = load_weather(fips)
        for idx, issue, fc_end in zip(g.index, g["issue_time"], g["fc_end"], strict=True):
            ii = int((issue - t0) / SLOT)
            hist_rows.append({"_row": idx, **fb.history_features(vals, ii, int(customers[fips]))})
            wx_rows.append(
                {"_row": idx, **(fb.weather_features(wx, issue, fc_end) if wx is not None else {})}
            )
    hist = pd.DataFrame(hist_rows).set_index("_row")
    wx = pd.DataFrame(wx_rows).set_index("_row")
    df = df.join(hist).join(wx)

    # -------- earlier storms in the same county whose outcome was known at issue_time
    known = df.loc[~df["excluded"], ["fips", "label_end", "peak_frac"]]
    df = df.merge(fb.past_storm_features(df[["storm_id", "fips", "issue_time"]], known),
                  on=["storm_id", "fips"], how="left")  # fmt: skip

    # -------- calendar, county, storm type
    df = df.join(fb.calendar_features(df["issue_time"]))
    county = ref.rename(
        columns={"lat": "county_lat", "lon": "county_lon", "land_km2": "county_land_km2",
                 "customers_per_km2": "county_customers_per_km2"}  # fmt: skip
    )[["fips", "county_lat", "county_lon", "county_land_km2", "county_customers_per_km2"]]
    df = df.merge(county, on="fips", how="left")
    df["county_log_customers"] = np.log10(df["total_customers"])
    df["fc_storm_type"] = df["dominant_type"].astype("category")
    df["fc_duration_h"] = (df["last_event_utc"] - df["first_event_utc"]).dt.total_seconds() / 3600

    # -------- exclusions
    if "fc_weather_hours" not in df:
        df["fc_weather_hours"] = 0
    has_wx = df["fc_weather_hours"].fillna(0) > 0
    df["flag_no_weather"] = False if allow_missing_weather else ~has_wx
    all_flags = [*FLAGS, "flag_no_weather"]
    df["excluded"] = df[all_flags].any(axis=1)
    tally = pd.DataFrame(
        {
            "rule": [*all_flags, "excluded_any", "kept"],
            "rows": [int(df[f].sum()) for f in all_flags]
            + [int(df["excluded"].sum()), int((~df["excluded"]).sum())],
        }
    )
    tally["pct_of_storm_county_rows"] = (100 * tally["rows"] / len(df)).round(2)

    keep_meta = ["storm_id", "fips", "state_fips", "issue_time", "label_start", "label_end",
                 "truncated", "first_event_utc", "last_event_utc", "total_customers"]  # fmt: skip
    state = df["fips"].str[:2].rename("state_fips")
    df = df.assign(state_fips=state)
    feat_cols = [c for c in df.columns if c.startswith(("county_", "hist_", "pre_", "fc_", "cal_"))]
    feat_cols = [c for c in feat_cols if c != "fc_end"]
    panel = df.loc[~df["excluded"], keep_meta + feat_cols + LABEL_COLS].reset_index(drop=True)
    return panel, tally


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--allow-missing-weather",
        action="store_true",
        help="build the panel without the Open-Meteo cache (weather columns NaN)",
    )
    args = ap.parse_args()
    ensure_dirs()
    panel, tally = build(args.allow_missing_weather)
    panel.to_parquet(PANEL, index=False)
    tally.to_csv(EXCLUSIONS, index=False)
    print(tally.to_string(index=False))
    n_storms = panel["storm_id"].nunique()
    print(f"panel: {len(panel):,} rows, {n_storms:,} storms, {panel.shape[1]} columns -> {PANEL}")


if __name__ == "__main__":
    main()
