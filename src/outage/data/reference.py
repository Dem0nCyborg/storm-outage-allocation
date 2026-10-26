"""Phase 1.0 reference tables: county attributes and county adjacency.

Outputs (data/interim/):
    county_ref.parquet       fips, state_fips, name, lat, lon, land_km2, total_customers,
                             customers_per_km2
    county_adjacency.parquet fips, neighbor_fips  (both directions, study counties only)

(NWS zone -> county mapping lives in noaa.py: every zone in NJ/NY/PA lies in one county and is
named after it, so zones are matched by name; no NWS correlation file is needed.)

Adjacency is computed from the TIGER 2023 polygons we already have (the Census adjacency file
is derived from the same geometry). Polygons are buffered by ADJ_BUFFER_M so counties that meet
only across a narrow river or a sliver gap still count as neighbours.

Usage:  uv run python -m outage.data.reference
"""

from __future__ import annotations

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd

from outage.paths import (
    ADJACENCY,
    COUNTIES_STUDY,
    COUNTY_REF,
    EAGLEI_PARQUET_DIR,
    TIGER_COUNTY_SHP,
    ensure_dirs,
)

ADJ_BUFFER_M = 500
EQUAL_AREA_CRS = "EPSG:5070"  # CONUS Albers, metres


def load_counties() -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(COUNTIES_STUDY)
    gdf["fips"] = gdf["fips"].astype(str).str.zfill(5)
    return gdf.sort_values("fips").reset_index(drop=True)


def compute_adjacency(gdf: gpd.GeoDataFrame, buffer_m: float = ADJ_BUFFER_M) -> pd.DataFrame:
    """Pairs of counties whose (slightly buffered) polygons intersect. Symmetric, no self-pairs."""
    proj = gdf[["fips", "geometry"]].to_crs(EQUAL_AREA_CRS)
    buf = proj.copy()
    buf["geometry"] = buf.geometry.buffer(buffer_m)
    pairs = gpd.sjoin(buf, proj, predicate="intersects", how="inner")
    out = pairs[["fips_left", "fips_right"]].rename(
        columns={"fips_left": "fips", "fips_right": "neighbor_fips"}
    )
    out = out[out["fips"] != out["neighbor_fips"]]
    # Symmetrize (buffering makes it symmetric in practice; this guarantees it).
    out = pd.concat([out, out.rename(columns={"fips": "neighbor_fips", "neighbor_fips": "fips"})])
    return out.drop_duplicates().sort_values(["fips", "neighbor_fips"]).reset_index(drop=True)


def county_customers_2024() -> pd.DataFrame:
    """Fixed per-county denominator for every year: the median 2024 EAGLE-I total_customers,
    raised to the largest customers_out ever reported (2019-2024) if that is bigger.
    (Hamilton NY: EAGLE-I says 2,566 customers but reports up to 7,289 out.)"""
    y2024 = (EAGLEI_PARQUET_DIR / "eaglei_2024.parquet").as_posix()
    allyears = (EAGLEI_PARQUET_DIR / "eaglei_*.parquet").as_posix()
    df = duckdb.sql(
        f"""
        WITH t AS (
            SELECT fips_code AS fips, CAST(median(total_customers) AS BIGINT) AS eaglei_2024
            FROM '{y2024}'
            WHERE substr(fips_code, 1, 2) IN ('34', '36', '42') AND total_customers IS NOT NULL
            GROUP BY 1
        ),
        m AS (
            SELECT fips_code AS fips, max(customers_out) AS max_out_ever
            FROM '{allyears}' WHERE substr(fips_code, 1, 2) IN ('34', '36', '42') GROUP BY 1
        )
        SELECT t.fips, t.eaglei_2024, m.max_out_ever FROM t LEFT JOIN m USING (fips)
        """
    ).df()
    raised = df["max_out_ever"] > df["eaglei_2024"]
    df["total_customers"] = df["eaglei_2024"].where(~raised, df["max_out_ever"]).astype("int64")
    df["denominator_source"] = np.where(raised, "max_customers_out", "eaglei_2024")
    return df[["fips", "total_customers", "denominator_source"]]


def land_area_km2() -> pd.DataFrame:
    """TIGER ALAND (land only). Polygon area would include coastal/lake water."""
    attrs = gpd.read_file(TIGER_COUNTY_SHP, ignore_geometry=True, columns=["GEOID", "ALAND"])
    return pd.DataFrame({"fips": attrs["GEOID"], "land_km2": (attrs["ALAND"] / 1e6).round(1)})


def build_county_ref(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    proj = gdf.to_crs(EQUAL_AREA_CRS)
    # representative_point is always inside the polygon (centroids of odd shapes may not be)
    pts = proj.geometry.representative_point().to_crs("EPSG:4326")
    ref = pd.DataFrame(
        {
            "fips": gdf["fips"],
            "state_fips": gdf["fips"].str[:2],
            "name": gdf["NAME"],
            "lat": pts.y.round(4),
            "lon": pts.x.round(4),
        }
    )
    ref = ref.merge(land_area_km2(), on="fips", how="left")
    ref = ref.merge(county_customers_2024(), on="fips", how="left")
    missing = ref.loc[ref["total_customers"].isna(), "fips"].tolist()
    if missing:
        raise ValueError(f"No 2024 total_customers for counties: {missing}")
    ref["customers_per_km2"] = (ref["total_customers"] / ref["land_km2"]).round(2)
    return ref


def main() -> None:
    ensure_dirs()
    gdf = load_counties()

    ref = build_county_ref(gdf)
    ref.to_parquet(COUNTY_REF, index=False)
    print(
        f"county_ref: {len(ref)} counties, {ref.total_customers.sum():,} customers -> {COUNTY_REF}"
    )
    raised = ref.loc[ref["denominator_source"] != "eaglei_2024", "name"].tolist()
    print(f"  denominator raised to max observed outage for: {raised}")

    adj = compute_adjacency(gdf)
    adj.to_parquet(ADJACENCY, index=False)
    deg = adj.groupby("fips").size()
    isolated = sorted(set(gdf["fips"]) - set(deg.index))
    print(
        f"adjacency: {len(adj)} directed pairs, neighbours per county "
        f"min {deg.min()} / median {deg.median():.0f} / max {deg.max()}; isolated: {isolated}"
    )


if __name__ == "__main__":
    main()
