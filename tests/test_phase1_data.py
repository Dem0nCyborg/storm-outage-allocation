"""Phase 1 checks against the real pipeline outputs. Skipped when data/ is not present
(teammates without the raw data can still run `make test`)."""

import duckdb
import pandas as pd
import pytest

from outage import paths

# These tests read the 15-minute grid (built from the raw EAGLE-I data), so they skip when the
# grid is missing, even if panel.parquet is present (e.g. a fresh clone with only the panel).
needs_data = pytest.mark.skipif(
    not any(paths.GRID_DIR.glob("grid_*.parquet")), reason="needs the grid: run `make data`"
)
GRID = (paths.GRID_DIR / "grid_*.parquet").as_posix()


def _grid_value(fips, ts):
    q = f"SELECT customers_out, status FROM '{GRID}' WHERE fips = ? AND ts = CAST(? AS TIMESTAMP)"
    return duckdb.execute(q, [fips, ts]).fetchone()


@needs_data
def test_grid_is_complete():
    n = duckdb.sql(f"SELECT count(*), count(DISTINCT fips) FROM '{GRID}'").fetchone()
    assert n[1] == 150
    slots = len(pd.date_range("2019-01-01", "2024-12-31 23:45", freq="15min"))
    assert n[0] == 150 * slots


@needs_data
def test_isaias_peak_matches_phase0_gate():
    assert _grid_value("34029", "2020-08-04 19:00:00") == (216_332, 1)  # Ocean NJ
    assert _grid_value("34025", "2020-08-04 20:15:00") == (202_864, 1)  # Monmouth NJ


@needs_data
def test_known_data_gaps_are_missing_not_zero():
    assert _grid_value("34025", "2022-12-24 12:00:00") == (None, 3)  # Nov 13 - Dec 31 2022
    assert _grid_value("34025", "2020-12-31 12:00:00") == (None, 3)  # Dec 31 after midnight


@needs_data
def test_blank_rows_stay_missing():
    n_blank_nonnull = duckdb.sql(
        f"SELECT count(*) FROM '{GRID}' WHERE status = 2 AND customers_out IS NOT NULL"
    ).fetchone()[0]
    n_blank = duckdb.sql(f"SELECT count(*) FROM '{GRID}' WHERE status = 2").fetchone()[0]
    assert n_blank > 0 and n_blank_nonnull == 0


@needs_data
def test_isaias_is_one_storm_with_big_monmouth_peak():
    panel = pd.read_parquet(paths.PANEL)
    row = panel[
        (panel["fips"] == "34025") & (panel["first_event_utc"].dt.date.astype(str) == "2020-08-04")
    ]
    assert len(row) == 1
    r = row.iloc[0]
    assert r["peak_customers_out"] == 202_864
    assert r["restoration_usable"] and 48 <= r["restoration_hours"] <= 168


@needs_data
def test_panel_invariants():
    panel = pd.read_parquet(paths.PANEL)
    assert not panel.duplicated(["storm_id", "fips"]).any()
    assert (panel["issue_time"] < panel["label_start"]).all()
    assert (panel["peak_frac"].dropna() <= 1.0).all()
    assert panel["peak_customers_out"].notna().all()
    leaky = [c for c in panel.columns if "footprint" in c or "damage" in c or "magnitude" in c]
    assert not leaky, f"post-hoc NOAA fields must not be features: {leaky}"
