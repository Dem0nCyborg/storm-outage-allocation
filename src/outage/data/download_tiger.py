"""Download the Census TIGER/Line 2023 county shapefile and save a study-area GeoParquet.

Usage:  uv run python -m outage.data.download_tiger
"""

from __future__ import annotations

import zipfile

import geopandas as gpd
import requests

from outage.config import load_base
from outage.paths import GEO_RAW, ensure_dirs

ZIP_NAME = "tl_2023_us_county.zip"
STUDY_COUNTIES = GEO_RAW / "counties_study.parquet"


def main() -> None:
    cfg = load_base()
    ensure_dirs()
    zpath = GEO_RAW / ZIP_NAME
    if not zpath.exists():
        r = requests.get(cfg.downloads.tiger_county_url, timeout=300)
        r.raise_for_status()
        zpath.write_bytes(r.content)

    shp_dir = GEO_RAW / "tl_2023_us_county"
    if not shp_dir.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(shp_dir)

    gdf = gpd.read_file(shp_dir / "tl_2023_us_county.shp")
    gdf = gdf[gdf["STATEFP"].isin(cfg.study.state_fips)].copy()
    gdf = gdf.rename(columns={"GEOID": "fips"})[["fips", "STATEFP", "NAME", "geometry"]]
    gdf.to_parquet(STUDY_COUNTIES)
    print(f"TIGER: {len(gdf)} counties in study states -> {STUDY_COUNTIES}")
    # NJ 21 + NY 62 + PA 67 = 150 expected
    if len(gdf) != 150:
        print("WARNING: expected 150 counties for NJ+NY+PA -- check the state list.")


if __name__ == "__main__":
    main()
