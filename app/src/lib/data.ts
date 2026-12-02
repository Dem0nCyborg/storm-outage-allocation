// Typed access to the precomputed files in public/data (written by `make demo-data`).
// Nothing here fits, samples or optimizes: every number comes from those files.

import type { FeatureCollection, Geometry } from "geojson";

export type PlanKey = string; // "oracle" | "<policy>|<mode>"
export const ORACLE = "oracle";

export interface PlanMeta {
  key: PlanKey;
  label: string;
  note: string;
}

export interface Manifest {
  generated_utc: string;
  git: { commit: string; dirty: boolean };
  headline: { elasticity: number; budget_share: number; restoration: string; recourse_value: number };
  budget_shares: number[];
  plans: PlanMeta[];
  years: Record<string, string>;
  families: Record<string, string[]>;
  n_storms: Record<string, number>;
  series_basis_points: number;
}

export interface StormRow {
  id: string;
  year: number;
  states: string[];
  type: string;
  family: string;
  start: string;
  end: string;
  n: number;
  out: number;
  pred_med: number;
  regret: Record<PlanKey, number>;
  damage?: Record<PlanKey, number>;
  max_wind_kt: number | null;
}

export interface PlanResult {
  x: number[];
  reserve: number;
  sent: number[];
  u: number[];
  hours: number[];
  ch: number[];
  damage: number;
  regret_pct: number;
}

export interface StormFile {
  id: string;
  year: number;
  type: string;
  family: string;
  noaa: { event_types: string; n_events: number; max_wind_kt: number | null; damage_property_usd: number | null };
  counties: {
    fips: string[];
    customers: number[];
    actual_peak: number[];
    actual_out: number[];
    q: number[][]; // [tau][county]
    lgbm: number[];
    local_crews: number[];
  };
  taus: number[];
  total: { actual_out: number; q: number[]; lgbm: number };
  need_crews: number;
  series: {
    t0: string;
    step_min: number;
    n: number;
    first_event: string;
    last_event: string;
    frac: number[][]; // [county][slot], basis points, -1 = no data
    peak_slot: (number | null)[];
  };
  plans: Record<string, { budget: number; plans: Record<PlanKey, PlanResult> }>;
  plan_keys: PlanKey[];
}

export interface CountyProps {
  fips: string;
  name: string;
  state: string;
  customers: number;
}
export interface StateProps {
  fips: string;
  name: string;
  abbr: string | null;
  modelled: boolean;
}

const BASE = `${import.meta.env.BASE_URL}data/`;

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(BASE + path);
  if (!r.ok) throw new Error(`Could not load ${path} (${r.status}). Run \`make demo-data\` first.`);
  return (await r.json()) as T;
}

export interface Boot {
  manifest: Manifest;
  storms: StormRow[];
  states: FeatureCollection<Geometry, StateProps>;
  counties: FeatureCollection<Geometry, CountyProps>;
}

export async function loadBoot(): Promise<Boot> {
  const [manifest, storms, states, counties] = await Promise.all([
    getJSON<Manifest>("manifest.json"),
    getJSON<StormRow[]>("storms.json"),
    getJSON<FeatureCollection<Geometry, StateProps>>("geo/states.json"),
    getJSON<FeatureCollection<Geometry, CountyProps>>("geo/counties.json"),
  ]);
  return { manifest, storms, states, counties };
}

// Per-storm files: cached promises (stale-while-revalidate is moot: the files never change while
// the page is open), prefetched on hover/focus intent.
const cache = new Map<string, Promise<StormFile>>();
export function loadStorm(id: string): Promise<StormFile> {
  let p = cache.get(id);
  if (!p) {
    p = getJSON<StormFile>(`storms/${id}.json`);
    p.catch(() => cache.delete(id));
    cache.set(id, p);
  }
  return p;
}
export const prefetchStorm = (id: string) => void loadStorm(id).catch(() => {});

/** The plans block for a budget share (keys are Python floats as strings: "1.0", "0.25"). */
export function plansAt(s: StormFile, share: number) {
  const k = Object.keys(s.plans).find((k) => Math.abs(parseFloat(k) - share) < 1e-9);
  if (!k) throw new Error(`no plans for budget share ${share}`);
  return s.plans[k];
}

export const STATE_NAME: Record<string, string> = { NJ: "New Jersey", NY: "New York", PA: "Pennsylvania" };
export const MODELLED = ["NJ", "NY", "PA"] as const;
