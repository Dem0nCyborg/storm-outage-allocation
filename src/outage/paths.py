"""Single source of truth for filesystem paths. Import these; never hard-code paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EAGLEI_RAW = RAW_DIR / "eaglei"
NOAA_RAW = RAW_DIR / "noaa"
WEATHER_RAW = RAW_DIR / "weather"
GEO_RAW = RAW_DIR / "geo"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# Key raw files
EAGLEI_PARQUET_DIR = EAGLEI_RAW / "parquet"  # one parquet per year
EAGLEI_COVERAGE_CSV = EAGLEI_RAW / "coverage_history.csv"
EAGLEI_COVERAGE_2023_CSV = EAGLEI_RAW / "coverage_by_year_2023release.csv"
COUNTIES_STUDY = GEO_RAW / "counties_study.parquet"
TIGER_COUNTY_SHP = GEO_RAW / "tl_2023_us_county" / "tl_2023_us_county.shp"
WEATHER_CACHE_DIR = WEATHER_RAW / "open_meteo"  # one parquet per county
ERA5_DIR = RAW_DIR / "era5"  # ERA5 grid (Phase 3 CNN): one or more netCDF files per month

# Interim (rebuilt, derived)
ADJACENCY = INTERIM_DIR / "county_adjacency.parquet"
COUNTY_REF = INTERIM_DIR / "county_ref.parquet"  # centroid, area, customers per county
GRID_DIR = INTERIM_DIR / "grid"  # grid_{year}.parquet: every county x every 15-min slot
FEED_SLOTS = INTERIM_DIR / "feed_slots.parquet"
NOAA_EVENTS = INTERIM_DIR / "noaa_events.parquet"
STORMS = INTERIM_DIR / "storms.parquet"
STORM_COUNTIES = INTERIM_DIR / "storm_counties.parquet"
COVERAGE_FLAGS = INTERIM_DIR / "coverage_flags.parquet"
LABELS = INTERIM_DIR / "labels.parquet"
WEATHER_HOURLY = INTERIM_DIR / "weather_hourly.parquet"

# Processed
PANEL = PROCESSED_DIR / "panel.parquet"
EXCLUSIONS = PROCESSED_DIR / "exclusions.csv"
GRIDS = PROCESSED_DIR / "grids.npz"  # 9x9 ERA5 weather patch per panel row (Phase 3 CNN)

_ALL_DIRS = [
    EAGLEI_RAW,
    EAGLEI_PARQUET_DIR,
    NOAA_RAW,
    WEATHER_RAW,
    WEATHER_CACHE_DIR,
    ERA5_DIR,
    GEO_RAW,
    INTERIM_DIR,
    GRID_DIR,
    PROCESSED_DIR,
    MODELS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
]


def ensure_dirs() -> None:
    """Create the (git-ignored) data/model directories. Safe to call repeatedly."""
    for d in _ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
