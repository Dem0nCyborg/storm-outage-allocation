"""EAGLE-I: CSV -> per-year parquet, with a normalized schema.

EAGLE-I itself is downloaded MANUALLY via Globus (see README, Phase 0.3). Drop the CSVs into
data/raw/eaglei/ and run:

    uv run python -m outage.data.download_eaglei

What this does, per year:
  * finds the customer-count column (it has been `sum` in older releases; newer releases may
    rename it -- add new names to CUSTOMER_COL_CANDIDATES if the script complains)
  * zero-pads FIPS to a 5-char string (CSV sniffers read 01001 as the integer 1001)
  * writes data/raw/eaglei/parquet/eaglei_{year}.parquet with columns:
        fips_code VARCHAR, county VARCHAR, state VARCHAR,
        customers_out BIGINT, run_start_time TIMESTAMP, year INTEGER,
        total_customers BIGINT
    (total_customers only exists in newer releases, e.g. 2024; it is all-NULL for years
    without it, so every year's parquet has the same schema)
  * prints a row/NULL report so problems surface now, not in Phase 1

Per-year files (rather than one big file) let you re-convert a single year and spot a bad year.
The CSVs are never edited; parquet is what everything downstream reads.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb

from outage.paths import EAGLEI_PARQUET_DIR, EAGLEI_RAW, ensure_dirs

FIPS_COL_CANDIDATES = ["fips_code", "fips", "county_fips"]
CUSTOMER_COL_CANDIDATES = ["sum", "customers_out", "customers_out_sum"]
TIME_COL_CANDIDATES = ["run_start_time", "timestamp", "datetime"]

_YEAR_RE = re.compile(r"eaglei_outages_(\d{4})\.csv$")


def _pick(cols: list[str], candidates: list[str], what: str, path: Path) -> str:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    raise SystemExit(
        f"{path.name}: could not find the {what} column. Columns are {cols}. "
        f"Add the right name to the candidates list in download_eaglei.py."
    )


def convert_one(csv_path: Path, out_dir: Path, con: duckdb.DuckDBPyConnection) -> dict:
    m = _YEAR_RE.search(csv_path.name)
    if not m:
        raise ValueError(f"Unexpected file name: {csv_path.name}")
    year = int(m.group(1))
    src = f"read_csv('{csv_path.as_posix()}', header=true, sample_size=-1)"

    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
    fips = _pick(cols, FIPS_COL_CANDIDATES, "FIPS", csv_path)
    cust = _pick(cols, CUSTOMER_COL_CANDIDATES, "customers-out", csv_path)
    tcol = _pick(cols, TIME_COL_CANDIDATES, "timestamp", csv_path)
    county = next((c for c in cols if c.lower() == "county"), None)
    state = next((c for c in cols if c.lower() == "state"), None)
    total = next((c for c in cols if c.lower() == "total_customers"), None)
    total_expr = f'TRY_CAST("{total}" AS BIGINT)' if total else "NULL::BIGINT"

    out = out_dir / f"eaglei_{year}.parquet"
    con.execute(
        f"""
        COPY (
          SELECT
            lpad(CAST("{fips}" AS VARCHAR), 5, '0')            AS fips_code,
            {f'"{county}"' if county else 'NULL'}::VARCHAR     AS county,
            {f'"{state}"' if state else 'NULL'}::VARCHAR       AS state,
            TRY_CAST("{cust}" AS BIGINT)                       AS customers_out,
            TRY_CAST("{tcol}" AS TIMESTAMP)                    AS run_start_time,
            {year}::INTEGER                                    AS year,
            {total_expr}                                       AS total_customers
          FROM {src}
        ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    )

    r = con.execute(
        f"""
        SELECT count(*),
               count(*) FILTER (WHERE fips_code IS NULL),
               count(*) FILTER (WHERE customers_out IS NULL),
               count(*) FILTER (WHERE run_start_time IS NULL),
               min(run_start_time), max(run_start_time)
        FROM '{out.as_posix()}'
    """
    ).fetchone()
    return {
        "year": year,
        "source_columns": cols,
        "customer_col": cust,
        "rows": r[0],
        "null_fips": r[1],
        "null_customers": r[2],
        "null_time": r[3],
        "t_min": r[4],
        "t_max": r[5],
    }


def main() -> None:
    ensure_dirs()
    csvs = sorted(EAGLEI_RAW.glob("eaglei_outages_*.csv"))
    if not csvs:
        raise SystemExit(f"No eaglei_outages_*.csv in {EAGLEI_RAW}. Finish the Globus transfer.")
    con = duckdb.connect()
    for p in csvs:
        rep = convert_one(p, EAGLEI_PARQUET_DIR, con)
        flag = "" if rep["null_time"] == rep["null_customers"] == 0 else "  <-- CHECK NULLS"
        print(
            f"{rep['year']}: {rep['rows']:>12,} rows | customers col='{rep['customer_col']}' | "
            f"null fips/cust/time = {rep['null_fips']}/{rep['null_customers']}/{rep['null_time']}"
            f" | {rep['t_min']} -> {rep['t_max']}{flag}"
        )
    print(f"Parquet written to {EAGLEI_PARQUET_DIR}")


if __name__ == "__main__":
    main()
