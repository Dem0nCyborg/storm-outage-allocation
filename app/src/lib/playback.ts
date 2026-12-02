import { gsap } from "gsap";
import type { PlanResult, StormFile } from "./data";

// Storm playback. Time is measured in 15-minute slots from the start of the storm window.
// The clock advances on GSAP's ticker and pushes the time to subscribers, which write to the DOM
// directly (no React render per frame).

export interface StormModel {
  file: StormFile;
  n: number;
  slots: number; // observed window length
  horizon: number; // playback length: observed window or the last modelled restoration, if later
  t0: number; // ms since epoch
  stepMs: number;
  peakSlot: number[];
  dispatchSlot: number; // all peaks known: held-back crews are sent
  firstEvent: number; // slot
  lastEvent: number; // slot
  out: number[]; // actual peak customers out per county
  frac: Int16Array[]; // basis points per county per slot, -1 = no data
  runMax: Float32Array[]; // running max of the share out (0..1), missing ignored
  total: Float64Array; // customers out across the storm's counties per slot
  totalMax: number;
}

export function buildModel(s: StormFile, shares: string[]): StormModel {
  const n = s.counties.fips.length;
  const slots = s.series.n;
  const stepMs = s.series.step_min * 60_000;
  const t0 = Date.parse(s.series.t0);
  const bp = 10_000;
  const peakSlot = s.series.peak_slot.map((p) => p ?? 0);
  const out = s.counties.actual_out;
  let endH = 0;
  for (const k of shares)
    for (const pr of Object.values(s.plans[k].plans))
      pr.hours.forEach((h, c) => (endH = Math.max(endH, peakSlot[c] / 4 + h)));
  const horizon = Math.max(slots, Math.ceil(endH * 4) + 8);
  const frac = s.series.frac.map((a) => Int16Array.from(a));
  const runMax = frac.map((a) => {
    const r = new Float32Array(a.length);
    let m = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i] >= 0) m = Math.max(m, a[i] / bp);
      r[i] = m;
    }
    return r;
  });
  const total = new Float64Array(slots);
  let totalMax = 0;
  for (let i = 0; i < slots; i++) {
    let v = 0;
    for (let c = 0; c < n; c++) if (frac[c][i] > 0) v += (frac[c][i] / bp) * s.counties.customers[c];
    total[i] = v;
    totalMax = Math.max(totalMax, v);
  }
  const at = (iso: string) => Math.max(0, Math.round((Date.parse(iso) - t0) / stepMs));
  return {
    file: s,
    n,
    slots,
    horizon,
    t0,
    stepMs,
    peakSlot,
    dispatchSlot: Math.max(...peakSlot),
    firstEvent: at(s.series.first_event),
    lastEvent: at(s.series.last_event),
    out,
    frac,
    runMax,
    total,
    totalMax,
  };
}

/** Modelled customer-hours lost up to time t (slots): each county is out at its actual peak from
 *  its observed peak time for the plan's modelled restoration hours (Phase 6 damage model). Built
 *  from each county's exported customer-hours and scaled so the value at the end equals the plan's
 *  Phase 6 damage exactly (the exported hours are rounded). */
const totals = new WeakMap<PlanResult, number>();
export function customerHours(m: StormModel, plan: PlanResult, t: number): number {
  let sum = totals.get(plan);
  if (sum === undefined) {
    sum = plan.ch.reduce((a, b) => a + b, 0);
    totals.set(plan, sum);
  }
  const scale = sum > 0 ? plan.damage / sum : 0;
  let v = 0;
  const th = t / 4;
  for (let c = 0; c < m.n; c++) {
    const d = th - m.peakSlot[c] / 4;
    if (d <= 0 || plan.ch[c] <= 0) continue;
    const h = plan.hours[c];
    v += plan.ch[c] * (h > 0 ? Math.min(d / h, 1) : 1);
  }
  return v * scale;
}

/** Customers still out (modelled) at time t under a plan. */
export function customersOutModel(m: StormModel, plan: PlanResult, t: number): number {
  let v = 0;
  const th = t / 4;
  for (let c = 0; c < m.n; c++) {
    const d = th - m.peakSlot[c] / 4;
    if (d > 0 && d < plan.hours[c]) v += m.out[c];
  }
  return v;
}

type Sub = (t: number) => void;

export class Clock {
  t = 0;
  playing = false;
  speed = 24; // slots per second (6 storm-hours per second)
  private subs = new Set<Sub>();
  private stateSubs = new Set<() => void>();
  constructor(public horizon: number) {}
  /** Attach to the frame loop (call from an effect; `stop` in its cleanup). */
  start() {
    gsap.ticker.add(this.tick);
  }
  stop() {
    gsap.ticker.remove(this.tick);
    this.playing = false;
  }
  private tick = (_: number, dt: number) => {
    if (!this.playing) return;
    const next = this.t + (this.speed * dt) / 1000;
    if (next >= this.horizon) {
      this.seek(this.horizon);
      this.pause();
    } else this.seek(next);
  };
  on(f: Sub) {
    this.subs.add(f);
    f(this.t);
    return () => void this.subs.delete(f);
  }
  onState(f: () => void) {
    this.stateSubs.add(f);
    return () => void this.stateSubs.delete(f);
  }
  private emitState() {
    this.stateSubs.forEach((f) => f());
  }
  seek(t: number) {
    this.t = Math.min(Math.max(t, 0), this.horizon);
    this.subs.forEach((f) => f(this.t));
  }
  play() {
    if (this.t >= this.horizon) this.seek(0);
    this.playing = true;
    this.emitState();
  }
  pause() {
    this.playing = false;
    this.emitState();
  }
  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }
  setSpeed(s: number) {
    this.speed = s;
    this.emitState();
  }
}

export const SPEEDS = [
  { label: "1×", v: 24, hint: "6 storm-hours a second" },
  { label: "2×", v: 48, hint: "12 storm-hours a second" },
  { label: "4×", v: 96, hint: "a storm-day a second" },
];

// Outage shading: share of customers out, binned (most county peaks are under 1%; the ones that
// matter for crews are 5% and up). Same edges as the project's playback figures.
export const OUT_EDGES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4];
export const OUT_LABELS = ["0", "0.5%", "1%", "2%", "5%", "10%", "20%", "40%+"];
export function outBin(share: number): number {
  let b = 0;
  while (b < OUT_EDGES.length && share >= OUT_EDGES[b]) b++;
  return b;
}
