"""Text version of the Phase 0.4 sanity checks. Plots live in notebooks/01_data_sanity.ipynb.

Usage:  make sanity
"""

import duckdb
import pandas as pd

from outage.data import sanity

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * (60 - len(title))}")


con = duckdb.connect()

section("Rows per year (all states)")
print(sanity.rows_per_year(con).to_string(index=False))

section("Study states: rows + counties reporting")
print(sanity.study_rows_per_year(con).to_string(index=False))
print("Expected county totals: NJ(34)=21, NY(36)=62, PA(42)=67")

section("Timestamp minute-of-hour (2020)")
print(sanity.timestamp_spacing(con).to_string(index=False))

section("Coverage history (study states)")
try:
    print(sanity.coverage_summary().to_string(index=False))
except FileNotFoundError:
    print("coverage_history.csv not found in data/raw/eaglei/ -- download it via Globus.")

section("Hurricane Isaias, Aug 2020 -- peak customers out")
isaias = sanity.isaias_series(con)
if isaias.empty:
    print("NO ROWS. Check fips padding / year file / timestamps before going further.")
else:
    peaks = isaias.groupby("county").agg(
        peak=("customers_out", "max"),
        peak_time=("customers_out", lambda s: isaias.loc[s.idxmax(), "run_start_time"]),
        rows=("customers_out", "size"),
    )
    print(peaks.to_string())
    print(
        "\nGATE: you should see peaks in the tens to hundreds of thousands on Aug 4. "
        "Plot it in the notebook to confirm the 'wall'."
    )
