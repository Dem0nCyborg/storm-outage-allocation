import { ORACLE, type Manifest, type StormRow } from "./data";

// Plan identity: colour (the project's figure colours) plus a short label; never colour alone.
export const PLAN_COLOR: Record<string, string> = {
  [ORACLE]: "var(--oracle)",
  "dist_copula|prepositioned": "var(--ours)",
  "dist_copula|recourse": "var(--ours)",
  "point_lgbm|prepositioned": "var(--lgbm)",
  "population|prepositioned": "var(--pop)",
  "wait_and_see|recourse": "var(--wait)",
};

export const SHORT: Record<string, string> = {
  [ORACLE]: "Hindsight",
  "dist_copula|prepositioned": "Our range",
  "dist_copula|recourse": "Ours, hold back",
  "point_lgbm|prepositioned": "LightGBM point",
  "population|prepositioned": "Customer share",
  "wait_and_see|recourse": "Hold all back",
};

export const isOurs = (k: string) => k.startsWith("dist_copula");
export const holdsBack = (k: string) => k.endsWith("|recourse");

/** Phase 7's total regret: sum of (plan - hindsight) customer-hours over storms, as a % of the
 *  hindsight plan's total, at the headline setting. */
export function totalRegret(storms: StormRow[], year: number, m: Manifest) {
  const rows = storms.filter((s) => s.year === year && s.damage);
  let den = 0;
  const num: Record<string, number> = {};
  for (const s of rows) {
    const d = s.damage!;
    den += d[ORACLE];
    for (const p of m.plans) if (p.key !== ORACLE) num[p.key] = (num[p.key] ?? 0) + Math.max(d[p.key] - d[ORACLE], 0);
  }
  return {
    n: rows.length,
    pct: Object.fromEntries(Object.entries(num).map(([k, v]) => [k, den > 0 ? (100 * v) / den : 0])),
  };
}
