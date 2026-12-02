import { geoAlbersUsa, geoPath } from "d3-geo";
import type { Boot, CountyProps, StateProps } from "./data";

// One projection for the whole app: Albers USA fitted into a fixed "world" box. The camera
// (camera.ts) pans and zooms that world; paths are computed once.
export const WORLD = { w: 1000, h: 620 };

export type BBox = [[number, number], [number, number]];

export interface Shape<P> {
  id: string;
  d: string;
  bbox: BBox;
  centroid: [number, number];
  p: P;
}

export interface Geo {
  states: Shape<StateProps>[];
  counties: Shape<CountyProps>[];
  county: Map<string, Shape<CountyProps>>;
  stateByAbbr: Map<string, Shape<StateProps>>;
  usBBox: BBox;
  /** County outline paths in a local box, for the small plan maps. */
  local: (fips: string[], w: number, h: number, pad?: number) => { fips: string; d: string }[];
  /** A county's polygons in world units: [polygon][ring][point], ring 0 the outline. */
  polygons: (fips: string) => [number, number][][][];
}

export function buildGeo(boot: Boot): Geo {
  const proj = geoAlbersUsa().fitExtent(
    [
      [8, 8],
      [WORLD.w - 8, WORLD.h - 8],
    ],
    boot.states,
  );
  const path = geoPath(proj).digits(2);
  const mk = <P extends { fips: string }>(f: GeoJSON.Feature<GeoJSON.Geometry, P>): Shape<P> => ({
    id: f.properties.fips,
    d: path(f) ?? "",
    bbox: path.bounds(f) as BBox,
    centroid: path.centroid(f) as [number, number],
    p: f.properties,
  });
  const states = boot.states.features.map((f) => mk(f));
  const counties = boot.counties.features.map((f) => mk(f));
  const county = new Map(counties.map((c) => [c.id, c]));
  const stateByAbbr = new Map(states.filter((s) => s.p.abbr).map((s) => [s.p.abbr as string, s]));
  const usBBox = union(states.filter((s) => !["02", "15"].includes(s.id)).map((s) => s.bbox));

  const localCache = new Map<string, { fips: string; d: string }[]>();
  const local = (fips: string[], w: number, h: number, pad = 4) => {
    const key = `${w}x${h}:${fips.join(",")}`;
    const hit = localCache.get(key);
    if (hit) return hit;
    const fc = {
      type: "FeatureCollection" as const,
      features: fips.map((f) => boot.counties.features.find((c) => c.properties.fips === f)!).filter(Boolean),
    };
    const lp = geoAlbersUsa().fitExtent(
      [
        [pad, pad],
        [w - pad, h - pad],
      ],
      fc,
    );
    const pp = geoPath(lp).digits(1);
    const out = fc.features.map((f) => ({ fips: f.properties.fips, d: pp(f) ?? "" }));
    localCache.set(key, out);
    return out;
  };

  const byFips = new Map(boot.counties.features.map((f) => [f.properties.fips, f]));
  const polyCache = new Map<string, [number, number][][][]>();
  const polygons = (fips: string) => {
    const hit = polyCache.get(fips);
    if (hit) return hit;
    const g = byFips.get(fips)?.geometry;
    const polys = !g ? [] : g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
    const out = polys.map((rings) =>
      rings.map((ring) => ring.map((pt) => proj(pt as [number, number]) ?? [0, 0]) as [number, number][]),
    );
    polyCache.set(fips, out);
    return out;
  };

  return { states, counties, county, stateByAbbr, usBBox, local, polygons };
}

export function union(boxes: BBox[]): BBox {
  let x0 = Infinity,
    y0 = Infinity,
    x1 = -Infinity,
    y1 = -Infinity;
  for (const [[a, b], [c, d]] of boxes) {
    x0 = Math.min(x0, a);
    y0 = Math.min(y0, b);
    x1 = Math.max(x1, c);
    y1 = Math.max(y1, d);
  }
  return [
    [x0, y0],
    [x1, y1],
  ];
}
