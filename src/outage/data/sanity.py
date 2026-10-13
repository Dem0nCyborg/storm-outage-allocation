"""Phase 0.4 sanity checks, as reusable functions (the notebook and scripts/sanity_check.py
both call these, so the logic lives in one place)."""

from __future__ import annotations

import duckdb
import pandas as pd

from outage.paths import EAGLEI_COVERAGE_CSV, EAGLEI_PARQUET_DIR

ALL_YEARS = (EAGLEI_PARQUET_DIR / "eaglei_*.parquet").as_posix()

# Hurricane/Tropical Storm Isaias crossed NJ on 2020-08-04.
ISAIAS_START = "2020-08-03"
ISAIAS_END = "2020-08-09"
ISAIAS_COUNTIES = {"34025": "Monmouth NJ", "34029": "Ocean NJ", "34003": "Bergen NJ"}

STUDY_STATE_FIPS = ("34", "36", "42")
STUDY_STATE_NAMES = ("New Jersey", "New York", "Pennsylvania", "NJ", "NY", "PA")


def rows_per_year(con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    con = con or duckdb.connect()
    return con.execute(
        f"""
        SELECT year, count(*) AS rows, count(DISTINCT fips_code) AS counties,
               min(run_start_time) AS first_ts, max(run_start_time) AS last_ts
        FROM '{ALL_YEARS}' GROUP BY year ORDER BY year
    """
    ).df()


def study_rows_per_year(con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    con = con or duckdb.connect()
    return con.execute(
        f"""
        SELECT year, substr(fips_code, 1, 2) AS state_fips,
               count(*) AS rows, count(DISTINCT fips_code) AS counties_reporting
        FROM '{ALL_YEARS}'
        WHERE substr(fips_code, 1, 2) IN {STUDY_STATE_FIPS}
        GROUP BY ALL ORDER BY year, state_fips
    """
    ).df()


def timestamp_spacing(con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Distribution of minute-of-hour. Expect mostly 0/15/30/45; anything else needs snapping."""
    con = con or duckdb.connect()
    return con.execute(
        f"""
        SELECT minute(run_start_time) AS minute, count(*) AS n
        FROM '{ALL_YEARS}' WHERE year = 2020
        GROUP BY 1 ORDER BY n DESC LIMIT 10
    """
    ).df()


def coverage_summary() -> pd.DataFrame:
    """Read coverage_history.csv and filter to study states. Column names are not assumed:
    the first column containing 'state' is used. Inspect the raw frame if this looks wrong."""
    cov = pd.read_csv(EAGLEI_COVERAGE_CSV)
    state_col = next((c for c in cov.columns if "state" in c.lower()), None)
    if state_col is None:
        return cov.head(20)
    vals = cov[state_col].astype(str).str.strip()
    mask = vals.isin(STUDY_STATE_NAMES) | vals.str.zfill(2).isin(STUDY_STATE_FIPS)
    return cov[mask]


def isaias_series(con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    con = con or duckdb.connect()
    fips = tuple(ISAIAS_COUNTIES)
    df = con.execute(
        f"""
        SELECT fips_code, run_start_time, customers_out
        FROM '{(EAGLEI_PARQUET_DIR / "eaglei_2020.parquet").as_posix()}'
        WHERE fips_code IN {fips}
          AND run_start_time BETWEEN TIMESTAMP '{ISAIAS_START}' AND TIMESTAMP '{ISAIAS_END}'
        ORDER BY fips_code, run_start_time
    """
    ).df()
    df["county"] = df["fips_code"].map(ISAIAS_COUNTIES)
    return df
