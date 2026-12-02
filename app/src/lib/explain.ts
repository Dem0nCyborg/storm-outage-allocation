import { ORACLE, plansAt, type Manifest } from "./data";
import type { Geo } from "./geo";
import { customerHours, type StormModel } from "./playback";
import { dateTime, int, one, pct } from "./format";
import { SHORT, holdsBack } from "./plans";

// Instant explanations, written from the storm's own numbers at the current playback time. No
// model is called: every number here is read from the exported files. The same facts are what a
// follow-up question may send to the language model, which must not use any other number.

export type ExplainTarget =
  | { kind: "county"; fips: string }
  | { kind: "plan"; key: string }
  | { kind: "total" }
  | { kind: "term"; id: string };

export interface Explanation {
  title: string;
  kicker: string;
  paragraphs: string[];
  facts: [string, string][];
  terms: string[];
  suggestions: string[];
}

const at = (m: StormModel, t: number) => new Date(m.t0 + t * m.stepMs);
const tauOf = (m: StormModel, tau: number) => m.file.taus.indexOf(tau);
const stateOf = (f: string) => (f.startsWith("34") ? "NJ" : f.startsWith("36") ? "NY" : "PA");
const share = (x: number, B: number) => (B > 0 ? `${Math.round((100 * x) / B)}%` : "0%");

export function explainCounty(m: StormModel, fips: string, t: number, budgetShare: number, geo: Geo): Explanation {
  const f = m.file;
  const c = f.counties.fips.indexOf(fips);
  const name = `${geo.county.get(fips)?.p.name ?? fips}, ${stateOf(fips)}`;
  const q = (tau: number) => f.counties.q[tauOf(m, tau)][c];
  const cust = f.counties.customers[c];
  const peak = f.counties.actual_peak[c];
  const peakT = m.peakSlot[c];
  const i = Math.min(Math.floor(t), m.slots - 1);
  const nowRaw = m.frac[c][i];
  const now = nowRaw < 0 ? null : nowRaw / 10_000;
  const done = t >= peakT;
  const blk = plansAt(f, budgetShare);
  const B = blk.budget;
  const P = blk.plans;

  const status = done
    ? `It peaked at ${pct(peak)} of its ${int(cust)} customers (about ${int(peak * cust)} without power) on ${dateTime(at(m, peakT))}.`
    : now === null
      ? `There is no outage report for this moment; the peak comes later in the storm.`
      : now === 0
        ? `Right now none of its ${int(cust)} customers are reported without power. Its peak is still to come.`
        : `Right now ${pct(now)} of its ${int(cust)} customers are without power (about ${int(now * cust)}). Its peak is still to come.`;
  const forecast = `Before the storm, our forecast put the peak at ${pct(q(0.5))} (median), most likely between ${pct(q(0.25))} and ${pct(q(0.75))}, and very likely between ${pct(q(0.05))} and ${pct(q(0.95))}. LightGBM's single number was ${pct(f.counties.lgbm[c])}.`;
  let verdict = "";
  if (done) {
    if (peak > q(0.95))
      verdict = `The actual peak came out above our 95th percentile: the storm hit harder here than the range allowed. By design that should happen about 1 time in 20; the models tend to under-call the largest outages.`;
    else if (peak < q(0.05)) verdict = `The actual peak came out below our 5th percentile: the storm spared this county more than expected.`;
    else verdict = `The actual peak landed inside our range.`;
  }
  const ours = P["dist_copula|prepositioned"];
  const lgbm = P["point_lgbm|prepositioned"];
  const hold = P["dist_copula|recourse"];
  const or = P[ORACLE];
  const none = [ours.x[c], lgbm.x[c], or.x[c], hold.sent[c]].every((v) => v < 0.005 * B);
  const crews = none
    ? `None of the plans sent a meaningful share of the storm's ${int(B)} mutual-aid crews here; this county's own crews handle it.`
    : `With ${int(B)} mutual-aid crews for the storm, our range placed ${share(ours.x[c], B)} of them here, LightGBM's plan ${share(lgbm.x[c], B)}, and the hindsight plan ${share(or.x[c], B)}.${
    hold.sent[c] > 0.05 ? ` Holding crews back, our plan sent ${share(hold.sent[c], B)} here once the peaks were known.` : ""
  }`;
  const restore =
    peak > 0
      ? `Modelled restoration here: ${one(ours.hours[c])} h with our range's crews, ${one(lgbm.hours[c])} h with LightGBM's, ${one(or.hours[c])} h with the hindsight plan's.`
      : "";

  return {
    title: name,
    kicker: "County",
    paragraphs: [status, forecast, verdict, crews, restore].filter(Boolean),
    facts: [
      ["Customers", int(cust)],
      ["Actual peak", pct(peak)],
      ["Out now", now === null ? "no data" : pct(now)],
      ["Our median", pct(q(0.5))],
      ["Our 5–95% range", `${pct(q(0.05))} – ${pct(q(0.95))}`],
      ["LightGBM", pct(f.counties.lgbm[c])],
      ["Crews, our range", share(ours.x[c], B)],
      ["Crews, LightGBM", share(lgbm.x[c], B)],
      ["Crews, hindsight", share(or.x[c], B)],
    ],
    terms: ["range", "lightgbm", "hindsight", "crews", "customer_hours"],
    suggestions: done
      ? peak > q(0.95)
        ? ["Why might the storm hit harder here than forecast?", "Would more crews here have helped?"]
        : ["Why did the plans put different numbers of crews here?", "What does the range tell a planner here?"]
      : ["What should a planner expect here?", "Why is the range so wide?"],
  };
}

const WHAT: Record<string, string> = {
  "dist_copula|prepositioned": "Places every crew before the storm, using our forecast range for each county.",
  "point_lgbm|prepositioned": "Places every crew before the storm, using LightGBM's single number for each county.",
  "population|prepositioned": "Places every crew before the storm in proportion to each county's customers, with no forecast.",
  "dist_copula|recourse": "Uses our range to place some crews before the storm and keeps the rest in reserve until each county's peak is known.",
  "wait_and_see|recourse": "Keeps every crew in reserve, with no forecast, and sends them once each county's peak is known.",
  [ORACLE]: "Places the crews knowing the actual outage in advance. Impossible in practice; it is the yardstick.",
};

export function explainPlan(m: StormModel, key: string, t: number, budgetShare: number, geo: Geo, man: Manifest): Explanation {
  const f = m.file;
  const blk = plansAt(f, budgetShare);
  const B = blk.budget;
  const p = blk.plans[key];
  const label = man.plans.find((x) => x.key === key)?.label ?? SHORT[key] ?? key;
  const name = (c: number) => geo.county.get(f.counties.fips[c])?.p.name ?? f.counties.fips[c];
  const final = (c: number) => p.x[c] + (holdsBack(key) ? p.sent[c] : 0);
  const top = f.counties.fips
    .map((_, c) => c)
    .sort((a, b) => final(b) - final(a))
    .slice(0, 3)
    .filter((c) => final(c) > 0.005 * B);
  const where = top.length
    ? `Most crews ended up in ${top.map((c) => `${name(c)} (${share(final(c), B)})`).join(", ")}.`
    : "No county received a meaningful share of the crews.";
  const hold = holdsBack(key)
    ? `It held back ${share(p.reserve, B)} of the ${int(B)} crews and sent them once every county had peaked (${dateTime(at(m, m.dispatchSlot))}).`
    : `All ${int(B)} crews were placed before the storm.`;
  const ours = blk.plans["dist_copula|prepositioned"];
  const so = customerHours(m, p, t);
  const result =
    key === ORACLE
      ? `It loses ${int(p.damage)} customer-hours (modelled), the least any placement of these crews could.`
      : `It loses ${int(p.damage)} customer-hours (modelled), ${one(p.regret_pct)}% more than the hindsight plan's ${int(blk.plans[ORACLE].damage)}.`;
  let compare = "";
  if (key !== "dist_copula|prepositioned" && key !== ORACLE) {
    const d = (100 * (p.damage - ours.damage)) / ours.damage;
    compare =
      Math.abs(d) < 0.5
        ? `About the same as our range on this storm.`
        : d < 0
          ? `On this storm it did ${one(-d)}% better than our range placing everything in advance. One storm can go either way; the 2024 totals are on the How it works page.`
          : `On this storm it lost ${one(d)}% more than our range placing everything in advance.`;
  }
  const now = t < Math.min(...m.peakSlot) ? "No county has peaked yet, so the count has not started." : `So far in the replay: ${int(so)} customer-hours.`;
  return {
    title: label,
    kicker: "Crew plan",
    paragraphs: [WHAT[key] ?? "", hold, where, result, compare, now].filter(Boolean),
    facts: [
      ["Crews", int(B)],
      ["Held back", share(p.reserve, B)],
      ["Customer-hours (modelled)", int(p.damage)],
      ["vs hindsight", key === ORACLE ? "0%" : `+${one(p.regret_pct)}%`],
      ["Our range (placed ahead)", int(ours.damage)],
    ],
    terms: key === ORACLE ? ["hindsight", "customer_hours"] : ["hindsight", "customer_hours", holdsBack(key) ? "held_back" : "crews"],
    suggestions:
      key === ORACLE
        ? ["Why can't a real plan do this?", "How is this plan worked out?"]
        : ["Why did this plan lose to hindsight?", "Why did it put crews where it did?"],
  };
}

export function explainTotal(m: StormModel): Explanation {
  const f = m.file;
  const q = (tau: number) => f.total.q[tauOf(m, tau)];
  const a = f.total.actual_out;
  const inside = a >= q(0.05) && a <= q(0.95);
  return {
    title: "The whole storm",
    kicker: "Storm total",
    paragraphs: [
      `Adding up each county's peak, ${int(a)} customers lost power in this storm (counties peak at different times, so fewer were out at any one moment).`,
      `Our forecast's median for this total was ${int(q(0.5))}, and 9 times in 10 it expected between ${int(q(0.05))} and ${int(q(0.95))}. LightGBM's county numbers add up to ${int(f.total.lgbm)}.`,
      inside ? "The actual total landed inside our range." : a > q(0.95) ? "The actual total came out above our range." : "The actual total came out below our range.",
    ],
    facts: [
      ["Actual (sum of peaks)", int(a)],
      ["Our median", int(q(0.5))],
      ["Our 5–95% range", `${int(q(0.05))} – ${int(q(0.95))}`],
      ["LightGBM, summed", int(f.total.lgbm)],
    ],
    terms: ["sum_of_peaks", "copula", "range"],
    suggestions: ["How can the storm total have a range?", "Why is the range so wide?"],
  };
}
