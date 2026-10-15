"""Phase 1.2 -- blind-spot detection. Never impute: detect, exclude, log.

One row per (storm, county) with independent flags; a row is excluded if any flag fires.

  A  state_coverage  EAGLE-I tracked < `min_pct_covered` of the state's customers that year
                     (min_pct_covered from the coverage files; 2024 has no coverage file, so
                     2024 rows can never fire A -- logged in decisions.md)
  B  flatline        the county reports exactly zero for the whole peak window while an
                     adjacent county in the same storm peaks above `flatline_neighbor_frac`
     all_missing     every slot in the peak window is blank or feed-down (no data at all)
  C  missing_data    more than `max_frac_missing` of the peak window is blank or feed-down
  D  residual        outages at label_start are already >= `residual_frac_of_peak` of the peak
                     (an earlier event is still being restored; the peak isn't this storm's)

Restoration labels have one more filter (not an exclusion of the row): `restoration_stale`.

Output: data/interim/coverage_flags.parquet

Usage:  uv run python -m outage.data.coverage
"""

from __future__ import annotations

import pandas as pd

from outage.config import load_targets
from outage.paths import (
    ADJACENCY,
    COVERAGE_FLAGS,
    EAGLEI_COVERAGE_2023_CSV,
    EAGLEI_COVERAGE_CSV,
    LABELS,
    STORMS,
    ensure_dirs,
)

STATE_ABBR_TO_FIPS = {"NJ": "34", "NY": "36", "PA": "42"}
FLAGS = ["flag_state_coverage", "flag_flatline", "flag_all_missing", "flag_missing_data",
         "flag_residual"]  # fmt: skip


def load_coverage() -> pd.DataFrame:
    """State-year min_pct_covered from both coverage files (2023 release wins on overlap)."""
    frames = []
    for path in [EAGLEI_COVERAGE_CSV, EAGLEI_COVERAGE_2023_CSV]:
        df = pd.read_csv(path, dtype=str)
        df["year"] = pd.to_datetime(df["year"], format="mixed").dt.year
        df["min_pct_covered"] = df["min_pct_covered"].astype(float)
        frames.append(df[["year", "state", "min_pct_covered"]])
    cov = pd.concat(frames).drop_duplicates(["year", "state"], keep="last")
    cov = cov[cov["state"].isin(STATE_ABBR_TO_FIPS)]
    cov["state_fips"] = cov["state"].map(STATE_ABBR_TO_FIPS)
    return cov[["state_fips", "year", "min_pct_covered"]].reset_index(drop=True)


def max_neighbor_peak(lab: pd.DataFrame, adj: pd.DataFrame) -> pd.Series:
    """For each (storm, county): the largest peak_frac among adjacent counties in the same storm."""
    pairs = lab[["storm_id", "fips"]].merge(adj, on="fips")
    nb = lab[["storm_id", "fips", "peak_frac"]].rename(
        columns={"fips": "neighbor_fips", "peak_frac": "nb_peak_frac"}
    )
    pairs = pairs.merge(nb, on=["storm_id", "neighbor_fips"], how="left")
    m = pairs.groupby(["storm_id", "fips"])["nb_peak_frac"].max()
    return lab.set_index(["storm_id", "fips"]).index.map(m).astype(float)


def compute_flags(
    lab: pd.DataFrame, storms: pd.DataFrame, adj: pd.DataFrame, cov, cfg
) -> pd.DataFrame:
    df = lab.merge(storms[["storm_id", "first_event_utc"]], on="storm_id", how="left")
    df["year"] = df["first_event_utc"].dt.year
    df["state_fips"] = df["fips"].str[:2]
    df = df.merge(cov, on=["state_fips", "year"], how="left")
    df["nb_peak_frac"] = max_neighbor_peak(df, adj)

    df["flag_state_coverage"] = df["min_pct_covered"] < cfg.min_pct_covered  # NaN -> False
    df["flag_flatline"] = df["all_zero"] & (df["nb_peak_frac"] > cfg.flatline_neighbor_frac)
    df["flag_all_missing"] = df["all_missing"]
    df["flag_missing_data"] = ~df["all_missing"] & (df["frac_missing"] > cfg.max_frac_missing)
    df["flag_residual"] = (df["peak_frac"] >= cfg.residual_min_peak_frac) & (
        df["out_at_start"] >= cfg.residual_frac_of_peak * df["peak_customers_out"]
    )
    df["excluded"] = df[FLAGS].any(axis=1)
    df["restoration_usable"] = (
        df["has_restoration_label"] & ~df["restoration_stale"] & ~df["excluded"]
    )
    return df[["storm_id", "fips", "min_pct_covered", "nb_peak_frac", *FLAGS, "excluded",
               "restoration_usable"]]  # fmt: skip


def main() -> None:
    cfg = load_targets().coverage
    ensure_dirs()
    lab = pd.read_parquet(LABELS)
    flags = compute_flags(
        lab, pd.read_parquet(STORMS), pd.read_parquet(ADJACENCY), load_coverage(), cfg
    )
    flags.to_parquet(COVERAGE_FLAGS, index=False)
    n = len(flags)
    print(f"coverage flags: {n:,} storm-county rows -> {COVERAGE_FLAGS}")
    for f in FLAGS:
        print(f"  {f:22s} {flags[f].sum():6,} ({flags[f].mean():.2%})")
    print(f"  {'EXCLUDED (any flag)':22s} {flags.excluded.sum():6,} ({flags.excluded.mean():.2%})")
    print(f"  restoration usable: {flags.restoration_usable.sum():,}")


if __name__ == "__main__":
    main()
