"""Phase 1.3c -- reverse check: big outage spikes with NO matching NOAA storm.

A county-day whose peak reaches `SPIKE_FRAC` of the county's customers but lies outside every
storm-county label window is either a NOAA reporting gap (a real storm NOAA missed or filed
under a type we don't use) or a data error. These rows are not in the panel; this report says
how much outage activity the storm definition misses.

Output: data/interim/unmatched_spikes.parquet

Usage:  uv run python -m outage.data.reverse_check
"""

from __future__ import annotations

import duckdb

from outage.paths import COUNTY_REF, GRID_DIR, INTERIM_DIR, STORM_COUNTIES, ensure_dirs

SPIKE_FRAC = 0.05  # county-day peak >= 5% of customers
UNMATCHED = INTERIM_DIR / "unmatched_spikes.parquet"


def main() -> None:
    ensure_dirs()
    grid = (GRID_DIR / "grid_*.parquet").as_posix()
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute(
        f"""
        CREATE TEMP TABLE spikes AS
        WITH daily AS (
            SELECT fips, date_trunc('day', ts) AS day, max(customers_out) AS peak,
                   arg_max(ts, customers_out) AS peak_ts
            FROM '{grid}' GROUP BY ALL
        )
        SELECT d.*, r.name, d.peak / r.total_customers AS peak_frac
        FROM daily d JOIN '{COUNTY_REF.as_posix()}' r USING (fips)
        WHERE d.peak >= {SPIKE_FRAC} * r.total_customers
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE unmatched AS
        SELECT s.* FROM spikes s
        WHERE NOT EXISTS (
            SELECT 1 FROM '{STORM_COUNTIES.as_posix()}' w
            WHERE w.fips = s.fips AND s.peak_ts BETWEEN w.label_start AND w.label_end
        )
        ORDER BY peak_frac DESC
        """
    )
    con.execute(f"COPY unmatched TO '{UNMATCHED.as_posix()}' (FORMAT parquet)")
    n_sp, n_un = con.execute(
        "SELECT (SELECT count(*) FROM spikes), count(*) FROM unmatched"
    ).fetchone()
    print(f"reverse check: {n_sp:,} county-days with peak >= {SPIKE_FRAC:.0%} of customers; "
          f"{n_un:,} ({n_un / n_sp:.1%}) not inside any storm window -> {UNMATCHED}")  # fmt: skip
    print(con.execute(
        "SELECT year(day) AS year, count(*) AS unmatched, count(DISTINCT day) AS days "
        "FROM unmatched GROUP BY 1 ORDER BY 1").df().to_string(index=False))  # fmt: skip
    print("largest:")
    print(con.execute("SELECT name, day::DATE AS day, peak, round(peak_frac, 3) AS frac "
                      "FROM unmatched LIMIT 8").df().to_string(index=False))  # fmt: skip


if __name__ == "__main__":
    main()
