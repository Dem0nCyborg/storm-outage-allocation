"""Phase 1.1 -- rebuild the full 15-minute grid (every study county x every slot).

EAGLE-I omits rows when a county has zero customers out, so an absent row usually means zero.
But a value can be in one of four states, and only one of them is a real zero:

    status  meaning                                              customers_out
    ------  ---------------------------------------------------  -------------
    0 ZERO     no row, and the national feed was up in that slot    0
    1 OBS      row with a number                                    the number
    2 BLANK    row with an empty customers_out (utility silent)     NULL
    3 NOFEED   no row, and the national feed was down / partial     NULL

"Feed down" is decided per 15-min slot from the national row count: a slot with no rows at all
(e.g. Dec 31 2019-21 after midnight, Nov 13 - Dec 31 2022) or with fewer than
`coverage.partial_feed_frac` x the rolling 7-day median count is NOFEED.
Off-grid timestamps (:16, :31, ...) are floored to the 15-min bucket.

Outputs:
    data/interim/feed_slots.parquet       ts, n_rows, rolling_median, feed_ok
    data/interim/grid/grid_{year}.parquet fips, ts, customers_out, status

Usage:  uv run python -m outage.data.rebuild_grid
"""

from __future__ import annotations

import duckdb

from outage.config import load_base, load_targets
from outage.paths import COUNTY_REF, EAGLEI_PARQUET_DIR, FEED_SLOTS, GRID_DIR, ensure_dirs

ZERO, OBS, BLANK, NOFEED = 0, 1, 2, 3
STATUS_NAMES = {ZERO: "zero", OBS: "observed", BLANK: "blank", NOFEED: "no_feed"}


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET preserve_insertion_order = false")
    return con


def build_feed_slots(con, years: list[int], partial_frac: float) -> None:
    """One row per 15-min slot in the study period with the national row count and feed_ok."""
    src = (EAGLEI_PARQUET_DIR / "eaglei_*.parquet").as_posix()
    y0, y1 = min(years), max(years)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE feed_slots AS
        WITH slots AS (
            SELECT unnest(generate_series(TIMESTAMP '{y0}-01-01', TIMESTAMP '{y1}-12-31 23:45:00',
                                          INTERVAL 15 MINUTE)) AS ts
        ),
        counts AS (
            SELECT time_bucket(INTERVAL 15 MINUTE, run_start_time) AS ts, count(*) AS n_rows
            FROM '{src}' GROUP BY 1
        ),
        j AS (
            SELECT s.ts, coalesce(c.n_rows, 0) AS n_rows
            FROM slots s LEFT JOIN counts c USING (ts)
        )
        SELECT ts, n_rows,
               median(n_rows) FILTER (WHERE n_rows > 0) OVER (
                   ORDER BY ts RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 3 DAY FOLLOWING
               ) AS rolling_median
        FROM j
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE feed_slots AS
        SELECT *, (n_rows > 0 AND n_rows >= {partial_frac} * coalesce(rolling_median, 0)) AS feed_ok
        FROM feed_slots
        """
    )
    con.execute(f"COPY feed_slots TO '{FEED_SLOTS.as_posix()}' (FORMAT parquet)")


def build_grid_year(con, year: int, state_fips: list[str]) -> dict:
    src = (EAGLEI_PARQUET_DIR / f"eaglei_{year}.parquet").as_posix()
    states = ", ".join(f"'{s}'" for s in state_fips)
    out = (GRID_DIR / f"grid_{year}.parquet").as_posix()
    con.execute(
        f"""
        COPY (
            WITH obs AS (
                SELECT fips_code AS fips,
                       time_bucket(INTERVAL 15 MINUTE, run_start_time) AS ts,
                       max(customers_out) AS val            -- NULL only if every row is blank
                FROM '{src}'
                WHERE substr(fips_code, 1, 2) IN ({states})
                GROUP BY ALL
            ),
            counties AS (SELECT fips FROM '{COUNTY_REF.as_posix()}'),
            slots AS (SELECT ts, feed_ok FROM feed_slots WHERE year(ts) = {year})
            SELECT c.fips, s.ts,
                   CASE WHEN o.fips IS NOT NULL THEN o.val
                        WHEN s.feed_ok THEN 0
                        ELSE NULL END::INTEGER AS customers_out,
                   CASE WHEN o.fips IS NOT NULL AND o.val IS NOT NULL THEN {OBS}
                        WHEN o.fips IS NOT NULL THEN {BLANK}
                        WHEN s.feed_ok THEN {ZERO}
                        ELSE {NOFEED} END::UTINYINT AS status
            FROM counties c CROSS JOIN slots s
            LEFT JOIN obs o ON o.fips = c.fips AND o.ts = s.ts
            ORDER BY c.fips, s.ts
        ) TO '{out}' (FORMAT parquet, ROW_GROUP_SIZE 1000000)
        """
    )
    return dict(
        con.execute(f"SELECT status, count(*) FROM '{out}' GROUP BY 1 ORDER BY 1").fetchall()
    )


def main() -> None:
    base, targets = load_base(), load_targets()
    ensure_dirs()
    con = connect()
    build_feed_slots(con, base.study.years, targets.coverage.partial_feed_frac)
    n_bad = con.execute("SELECT count(*) FILTER (WHERE NOT feed_ok), count(*) FROM feed_slots")
    bad, tot = n_bad.fetchone()
    print(f"feed slots: {tot:,} total, {bad:,} feed-down ({bad / tot:.2%})")

    for year in base.study.years:
        counts = build_grid_year(con, year, base.study.state_fips)
        total = sum(counts.values())
        parts = ", ".join(f"{STATUS_NAMES[k]} {v / total:.2%}" for k, v in counts.items())
        print(f"grid {year}: {total:,} rows -- {parts}")


if __name__ == "__main__":
    main()
