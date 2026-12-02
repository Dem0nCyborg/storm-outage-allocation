import { useEffect, useMemo, useRef, useState } from "react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import { loadStorm, plansAt, ORACLE, type Boot, type StormFile } from "../lib/data";
import type { Geo } from "../lib/geo";
import { int, pct, short } from "../lib/format";
import { PLAN_COLOR } from "../lib/plans";
import { go, reducedMotion } from "../lib/store";
import { ArrowLeft } from "./Icons";

gsap.registerPlugin(ScrollTrigger);

// "How it works": a scrolling explainer. Text on the left, one sticky figure on the right that
// changes with the step. Every figure is real data from the exported files, except the first,
// which is labelled as an illustration. Smooth scrolling (Lenis) drives GSAP ScrollTrigger.

const EXAMPLE = "20240809_01"; // Strong wind, Aug 9 2024 (test year); Phase 7's crew-map storm
const EXAMPLE_COUNTY = "36025"; // Delaware County, NY

interface Results {
  [year: string]: {
    n_storms: number;
    levels: { plan: string; share: number; pct: number; lo: number; hi: number }[];
    gaps: { model: string; reference: string; share: number; rel: number; lo: number; hi: number; verdict: string }[];
  };
}

const STEPS = [
  {
    id: "problem",
    title: "One number per county is not enough",
    body: [
      "Before a storm, utilities stage mutual-aid repair crews in the counties they expect to be hit hardest. The plan usually rests on one predicted outage number per county.",
      "Two counties with the same prediction are not the same problem. One may land close to it; the other may swing from a few thousand customers to tens of thousands. With a fixed number of crews, those call for different decisions.",
    ],
  },
  {
    id: "data",
    title: "What we learned from",
    body: [
      "Six years (2019–2024) of county outage counts from the DOE's EAGLE-I feed, every 15 minutes, joined to NOAA storm reports and hourly weather, for the 150 counties of New Jersey, New York and Pennsylvania.",
      "Models were built and tuned on 2019–2023. 2024 was held out for the final test, with every setting frozen beforehand. Each dot is one storm of 2023 or 2024.",
    ],
  },
  {
    id: "range",
    title: "A range, not a number",
    body: [
      "For every county we forecast the storm's peak share of customers out as a set of quantiles (LightGBM quantile models, corrected on held-out storms), so each county gets a median and a 5–95% range.",
      "Delaware County, New York, on August 9, 2024: LightGBM's single number said 13%. Our median said 6%, but the range ran to 35%. Scroll to see what happened.",
    ],
  },
  {
    id: "together",
    title: "Counties are hit together",
    body: [
      "A storm does not draw each county's outage separately: neighbours tend to be hit together. A Gaussian copula, with correlation that falls with distance, ties the county ranges into 1,000 joint scenarios per storm.",
      "That gives a range for the whole storm, too. When every crew is placed in advance only each county's average matters, so the copula changes little there; it matters once crews are held back.",
    ],
  },
  {
    id: "crews",
    title: "Placing the crews",
    body: [
      "Every plan uses the same optimizer: crews go where they save the most customer-hours, with diminishing returns per extra crew. Only the forecast it is given differs.",
      "Fed the range, the plan spreads crews across counties that could be hit hard. Fed one number, it concentrates them where that number is highest. Bars: share of the storm's mutual-aid crews.",
    ],
  },
  {
    id: "holdback",
    title: "Or hold some back",
    body: [
      "A plan may also keep crews in reserve and send them once each county's peak is known. A late crew arrives behind the others, so we count it as worth half a crew placed in advance (an assumption, not a measurement).",
      "With the range, this plan held back about three-quarters of the crews for this storm, then sent them to where the outage turned out to be.",
    ],
  },
  {
    id: "results",
    title: "What it was worth in 2024",
    body: [
      "Across the 237 held-out storms, measured as customer-hours lost beyond a plan made in hindsight: any forecast beats placing crews by county size by about a third, and holding crews back roughly halves the excess.",
      "Placing everything in advance, the range ties LightGBM's best single number. It beats its own median by up to 13% when crews are scarce, and when crews are held back the forecast adds 4–8% over a rule that waits for the peaks without one, once crews are not scarce.",
    ],
  },
  {
    id: "limits",
    title: "What this does not show",
    body: [
      "Customer-hours come from a model of restoration with assumed crew effects (elasticity 0.6, a held-back crew worth half), not from crews actually moved. The weather inputs are reanalysis, i.e. a perfect forecast, so skill is overstated. The hold-back plans see the true peaks when they dispatch.",
      "The 2024 storms were looked at more than once over the project, always with settings frozen first. Storms differ so much that plan levels overlap; the paired comparisons are what separate the plans.",
    ],
  },
];

export default function Story({ boot, geo }: { boot: Boot; geo: Geo }) {
  const wrap = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState(0);
  const [storm, setStorm] = useState<StormFile | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const progress = useRef<Record<string, number>>({});
  const listeners = useRef(new Set<() => void>());

  useEffect(() => {
    loadStorm(EXAMPLE).then(setStorm, () => {});
    fetch(`${import.meta.env.BASE_URL}data/results.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setResults, () => {});
  }, []);

  useEffect(() => {
    const w = wrap.current!;
    const reduce = reducedMotion();
    const lenis = reduce ? null : new Lenis({ wrapper: w, content: content.current!, lerp: 0.09, smoothWheel: true });
    const raf = (t: number) => lenis?.raf(t * 1000);
    if (lenis) {
      lenis.on("scroll", ScrollTrigger.update);
      gsap.ticker.add(raf);
      gsap.ticker.lagSmoothing(0);
    }
    const triggers: ScrollTrigger[] = [];
    STEPS.forEach((s, i) => {
      const el = w.querySelector<HTMLElement>(`[data-step="${s.id}"]`)!;
      triggers.push(
        ScrollTrigger.create({
          trigger: el,
          scroller: w,
          start: "top 60%",
          end: "bottom 40%",
          onToggle: (self) => self.isActive && setStep(i),
          onUpdate: (self) => {
            progress.current[s.id] = self.progress;
            listeners.current.forEach((f) => f());
          },
        }),
      );
      if (!reduce) {
        const parts = el.querySelectorAll(".st-reveal");
        triggers.push(
          ScrollTrigger.create({
            trigger: el,
            scroller: w,
            start: "top 78%",
            once: true,
            onEnter: () =>
              gsap.fromTo(parts, { opacity: 0, y: 18 }, { opacity: 1, y: 0, duration: 0.7, ease: "power3.out", stagger: 0.08 }),
          }),
        );
      }
    });
    return () => {
      triggers.forEach((t) => t.kill());
      if (lenis) {
        gsap.ticker.remove(raf);
        lenis.destroy();
      }
    };
  }, []);

  const sub = (f: () => void) => {
    listeners.current.add(f);
    f();
    return () => void listeners.current.delete(f);
  };
  const prog = (id: string) => progress.current[id] ?? 0;

  return (
    <div className="story" ref={wrap}>
      <div ref={content} className="story-inner">
        <header className="story-top">
          <button className="btn" onClick={() => go({ how: false })}>
            <ArrowLeft size={15} /> Back to the map
          </button>
          <span className="muted">
            <kbd>Esc</kbd> closes
          </span>
        </header>
        <div className="story-grid">
          <div className="story-steps">
            {STEPS.map((s, i) => (
              <section key={s.id} data-step={s.id} className="story-step" data-active={i === step}>
                <h2 className="st-reveal">{s.title}</h2>
                {s.body.map((p, j) => (
                  <p key={j} className="st-reveal">
                    {p}
                  </p>
                ))}
                {s.id === "limits" && (
                  <div className="st-reveal row gap-2 wrap" style={{ marginTop: 8 }}>
                    <button className="chip-btn" onClick={() => go({ how: false, state: "NY", storm: EXAMPLE })}>
                      Replay the Aug 9, 2024 storm
                    </button>
                    <button className="chip-btn" onClick={() => go({ how: false })}>
                      Pick a state
                    </button>
                  </div>
                )}
                {/* compact screens: the figure sits under its own text */}
                <div className="story-figure-inline" aria-hidden="true" />
              </section>
            ))}
          </div>
          <div className="story-visual" aria-live="polite">
            <Figure
              step={STEPS[step].id}
              boot={boot}
              geo={geo}
              storm={storm}
              results={results}
              sub={sub}
              prog={prog}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

function Figure(props: {
  step: string;
  boot: Boot;
  geo: Geo;
  storm: StormFile | null;
  results: Results | null;
  sub: (f: () => void) => () => void;
  prog: (id: string) => number;
}) {
  const { step } = props;
  return (
    <div className="fig" key={step}>
      {step === "problem" && <FigProblem />}
      {step === "data" && <FigData boot={props.boot} />}
      {step === "range" && props.storm && <FigRange storm={props.storm} sub={props.sub} prog={props.prog} />}
      {step === "together" && props.storm && <FigTotal storm={props.storm} />}
      {step === "crews" && props.storm && <FigCrews storm={props.storm} geo={props.geo} />}
      {step === "holdback" && props.storm && <FigHold storm={props.storm} geo={props.geo} sub={props.sub} prog={props.prog} />}
      {step === "results" && props.results && <FigResults results={props.results} />}
      {step === "limits" && props.results && <FigResults results={props.results} compact />}
      {!props.storm && ["range", "together", "crews", "holdback"].includes(step) && <div className="sk" style={{ height: 240 }} />}
    </div>
  );
}

/* ---- figures ---- */

const LO = Math.log10(0.0005);
const lx = (v: number, w: number) => ((Math.log10(Math.max(v, 0.0005)) - LO) / -LO) * w;

function FigProblem() {
  // illustration: two counties with the same point forecast and very different ranges
  const W = 460;
  const x = (v: number) => 20 + (v / 64_000) * (W - 40);
  const rows = [
    { name: "County A", lo: 9_000, hi: 15_000 },
    { name: "County B", lo: 3_000, hi: 60_000 },
  ];
  return (
    <figure className="fig-card">
      <figcaption>
        <b>Same number, different problem</b>
        <span className="tag">Illustration, not data</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} 150`} width="100%">
        {rows.map((r, i) => (
          <g key={r.name} transform={`translate(0,${30 + i * 60})`}>
            <text x={20} y={-10} className="f-lab">
              {r.name}
            </text>
            <rect x={x(r.lo)} y={-4} width={x(r.hi) - x(r.lo)} height={8} rx={4} className="f-range" />
            <rect x={x(12_000) - 5} y={-5} width={10} height={10} transform={`rotate(45 ${x(12_000)} 0)`} fill="var(--lgbm)" />
            <text x={x(r.hi) + 8} y={4} className="f-small">
              {short(r.lo)}–{short(r.hi)}
            </text>
          </g>
        ))}
        <text x={x(12_000)} y={142} textAnchor="middle" className="f-small">
          both predicted 12K customers out
        </text>
      </svg>
    </figure>
  );
}

function FigData({ boot }: { boot: Boot }) {
  const W = 480;
  const H = 170;
  const t0 = Date.UTC(2023, 0, 1);
  const t1 = Date.UTC(2025, 0, 1);
  const rows = boot.storms;
  const max = Math.max(...rows.map((r) => r.out));
  return (
    <figure className="fig-card">
      <figcaption>
        <b>{rows.length} storms, 2023 and 2024</b>
        <span className="muted">size: customers out at peak, summed over counties</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%">
        <line x1={W / 2} x2={W / 2} y1={10} y2={H - 24} className="f-grid" />
        <text x={W / 4} y={H - 6} textAnchor="middle" className="f-small">
          2023 · validation
        </text>
        <text x={(3 * W) / 4} y={H - 6} textAnchor="middle" className="f-small">
          2024 · test
        </text>
        {rows.map((r, i) => {
          const cx = 10 + ((Date.parse(r.start) - t0) / (t1 - t0)) * (W - 20);
          const cy = 20 + ((i * 37) % 100) + 10 * Math.sin(i);
          return (
            <circle
              key={r.id}
              cx={cx}
              cy={cy}
              r={1.5 + 9 * Math.sqrt(r.out / max)}
              className="f-dot"
              style={{ animationDelay: `${Math.min(900, (cx / W) * 900)}ms` }}
            />
          );
        })}
      </svg>
      <p className="f-note muted">Vertical position only spreads the dots out.</p>
    </figure>
  );
}

function FigRange({ storm, sub, prog }: { storm: StormFile; sub: (f: () => void) => () => void; prog: (id: string) => number }) {
  const c = storm.counties.fips.indexOf(EXAMPLE_COUNTY);
  const q = (t: number) => storm.counties.q[storm.taus.indexOf(t)][c];
  const peak = storm.counties.actual_peak[c];
  const W = 460;
  const dot = useRef<SVGGElement>(null);
  const val = useRef<SVGTextElement>(null);
  useEffect(
    () =>
      sub(() => {
        const p = Math.min(1, Math.max(0, (prog("range") - 0.15) / 0.6));
        const v = 0.0005 + (peak - 0.0005) * gsap.parseEase("power2.out")(p);
        dot.current?.setAttribute("transform", `translate(${lx(v, W - 40) + 20},0)`);
        if (val.current) val.current.textContent = p >= 1 ? `actual peak ${pct(peak)}` : pct(v);
      }),
    [sub, prog, peak],
  );
  return (
    <figure className="fig-card">
      <figcaption>
        <b>Delaware County, NY · Aug 9, 2024</b>
        <span className="muted">share of customers out at the peak (log scale)</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} 150`} width="100%">
        {[0.001, 0.01, 0.1].map((t, i) => (
          <g key={t}>
            <line x1={lx(t, W - 40) + 20} x2={lx(t, W - 40) + 20} y1={30} y2={110} className="f-grid" />
            <text x={lx(t, W - 40) + 20} y={128} textAnchor="middle" className="f-small">
              {["0.1%", "1%", "10%"][i]}
            </text>
          </g>
        ))}
        <rect x={lx(q(0.05), W - 40) + 20} y={64} width={lx(q(0.95), W - 40) - lx(q(0.05), W - 40)} height={12} rx={6} className="f-range" />
        <rect x={lx(q(0.25), W - 40) + 20} y={64} width={lx(q(0.75), W - 40) - lx(q(0.25), W - 40)} height={12} rx={2} className="f-range50" />
        <rect x={lx(q(0.5), W - 40) + 19} y={58} width={2.5} height={24} rx={1} fill="var(--text-1)" />
        <text x={lx(q(0.5), W - 40) + 20} y={50} textAnchor="middle" className="f-small">
          our median {pct(q(0.5))}
        </text>
        <g transform={`translate(${lx(storm.counties.lgbm[c], W - 40) + 20},70)`}>
          <rect x={-6} y={-6} width={12} height={12} transform="rotate(45)" fill="var(--lgbm)" />
          <text y={30} textAnchor="middle" className="f-small">
            LightGBM {pct(storm.counties.lgbm[c])}
          </text>
        </g>
        <g ref={dot}>
          <circle cx={0} cy={70} r={8} fill="var(--ink)" stroke="var(--surface-1)" strokeWidth={3} />
          <text ref={val} x={0} y={24} textAnchor="middle" className="f-lab" />
        </g>
      </svg>
      <p className="f-note muted">
        Bar: our 5–95% range ({pct(q(0.05))}–{pct(q(0.95))}), darker 25–75%. In 2024 overall, the actual peak stayed under
        our 95th percentile 92.8% of the time (aim 95%).
      </p>
    </figure>
  );
}

function FigTotal({ storm }: { storm: StormFile }) {
  const q = (t: number) => storm.total.q[storm.taus.indexOf(t)];
  const max = Math.max(q(0.99), storm.total.lgbm, storm.total.actual_out) * 1.05;
  const W = 460;
  const x = (v: number) => 20 + (v / max) * (W - 40);
  return (
    <figure className="fig-card">
      <figcaption>
        <b>The whole storm · Aug 9, 2024</b>
        <span className="muted">customers out at peak, summed over its 27 counties</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} 140`} width="100%">
        <rect x={x(q(0.05))} y={54} width={x(q(0.95)) - x(q(0.05))} height={14} rx={7} className="f-range f-grow" />
        <rect x={x(q(0.25))} y={54} width={x(q(0.75)) - x(q(0.25))} height={14} rx={2} className="f-range50 f-grow" />
        <rect x={x(q(0.5)) - 1} y={46} width={2.5} height={30} fill="var(--text-1)" />
        <text x={x(q(0.5))} y={38} textAnchor="middle" className="f-small">
          median {short(q(0.5))}
        </text>
        <g transform={`translate(${x(storm.total.lgbm)},61)`}>
          <rect x={-6} y={-6} width={12} height={12} transform="rotate(45)" fill="var(--lgbm)" />
          <text y={34} textAnchor="middle" className="f-small">
            LightGBM, summed {short(storm.total.lgbm)}
          </text>
        </g>
        <circle cx={x(storm.total.actual_out)} cy={61} r={8} fill="var(--ink)" stroke="var(--surface-1)" strokeWidth={3} />
        <text x={x(storm.total.actual_out)} y={104} textAnchor="middle" className="f-lab">
          actual {short(storm.total.actual_out)}
        </text>
      </svg>
      <p className="f-note muted">
        5–95% range of the storm total over 1,000 joint scenarios: {short(q(0.05))}–{short(q(0.95))}.
      </p>
    </figure>
  );
}

function topCounties(storm: StormFile, share: number, n: number) {
  const blk = plansAt(storm, share);
  const or = blk.plans[ORACLE].x;
  return storm.counties.fips
    .map((f, c) => ({ f, c }))
    .sort((a, b) => or[b.c] + blk.plans["point_lgbm|prepositioned"].x[b.c] - (or[a.c] + blk.plans["point_lgbm|prepositioned"].x[a.c]))
    .slice(0, n);
}

function FigCrews({ storm, geo }: { storm: StormFile; geo: Geo }) {
  const blk = plansAt(storm, 1);
  const B = blk.budget;
  const keys = ["dist_copula|prepositioned", "point_lgbm|prepositioned", ORACLE];
  const rows = useMemo(() => topCounties(storm, 1, 7), [storm]);
  const max = Math.max(...rows.flatMap((r) => keys.map((k) => blk.plans[k].x[r.c] / B)));
  return (
    <figure className="fig-card">
      <figcaption>
        <b>Where the crews went · Aug 9, 2024</b>
        <span className="muted">share of {int(B)} mutual-aid crews, all placed before the storm</span>
      </figcaption>
      <div className="f-legend">
        {keys.map((k) => (
          <span key={k} className="lg">
            <i className="key" style={{ background: PLAN_COLOR[k] }} />
            {k === ORACLE ? "Hindsight" : k.startsWith("dist") ? "Our range" : "LightGBM point"}
          </span>
        ))}
      </div>
      <div className="f-bars">
        {rows.map((r, i) => (
          <div key={r.f} className="f-bar-row">
            <span className="f-bar-name">{geo.county.get(r.f)?.p.name}</span>
            <span className="f-bar-set">
              {keys.map((k, j) => (
                <span
                  key={k}
                  className="f-bar"
                  style={{
                    width: `${(100 * blk.plans[k].x[r.c]) / B / max}%`,
                    background: PLAN_COLOR[k],
                    transitionDelay: `${i * 50 + j * 30}ms`,
                  }}
                />
              ))}
            </span>
            <span className="f-bar-val num">
              {keys.map((k) => `${Math.round((100 * blk.plans[k].x[r.c]) / B)}%`).join(" · ")}
            </span>
          </div>
        ))}
      </div>
      <p className="f-note muted">
        Customer-hours lost beyond hindsight in this storm: our range +{blk.plans["dist_copula|prepositioned"].regret_pct.toFixed(0)}%,
        LightGBM +{blk.plans["point_lgbm|prepositioned"].regret_pct.toFixed(0)}% (modelled).
      </p>
    </figure>
  );
}

function FigHold({
  storm,
  geo,
  sub,
  prog,
}: {
  storm: StormFile;
  geo: Geo;
  sub: (f: () => void) => () => void;
  prog: (id: string) => number;
}) {
  const blk = plansAt(storm, 1);
  const p = blk.plans["dist_copula|recourse"];
  const B = blk.budget;
  const rows = useMemo(() => topCounties(storm, 1, 7), [storm]);
  const max = Math.max(...rows.map((r) => (p.x[r.c] + p.sent[r.c]) / B), 0.01);
  const sentRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const reserveRef = useRef<HTMLSpanElement>(null);
  useEffect(
    () =>
      sub(() => {
        const t = Math.min(1, Math.max(0, (prog("holdback") - 0.25) / 0.45));
        sentRefs.current.forEach((el, i) => {
          if (el) el.style.transform = `scaleX(${t})`;
          void i;
        });
        if (reserveRef.current) reserveRef.current.textContent = `${Math.round((100 * p.reserve * (1 - t)) / B)}%`;
      }),
    [sub, prog, p, B],
  );
  return (
    <figure className="fig-card">
      <figcaption>
        <b>Holding crews back · Aug 9, 2024</b>
        <span className="muted">
          in reserve: <span ref={reserveRef} className="num" /> of {int(B)} crews
        </span>
      </figcaption>
      <div className="f-legend">
        <span className="lg">
          <i className="key" style={{ background: "var(--ours)" }} />
          placed before the storm
        </span>
        <span className="lg">
          <i className="key" style={{ background: "var(--wait)" }} />
          sent once the peaks are known
        </span>
      </div>
      <div className="f-bars">
        {rows.map((r, i) => (
          <div key={r.f} className="f-bar-row">
            <span className="f-bar-name">{geo.county.get(r.f)?.p.name}</span>
            <span className="f-bar-set one">
              <span className="f-stack">
                <span style={{ width: `${(100 * p.x[r.c]) / B / max}%`, background: "var(--ours)" }} />
                <span
                  ref={(el) => void (sentRefs.current[i] = el)}
                  className="f-sent"
                  style={{ width: `${(100 * p.sent[r.c]) / B / max}%`, background: "var(--wait)" }}
                />
              </span>
            </span>
            <span className="f-bar-val num">{Math.round((100 * (p.x[r.c] + p.sent[r.c])) / B)}%</span>
          </div>
        ))}
      </div>
      <p className="f-note muted">
        Scroll to send the reserve. Beyond hindsight: +{p.regret_pct.toFixed(0)}% for this plan, against +
        {blk.plans["dist_copula|prepositioned"].regret_pct.toFixed(0)}% placing everything in advance (modelled).
      </p>
    </figure>
  );
}

const PLAN_LABEL: Record<string, string> = {
  "population|prepositioned": "Share of customers",
  "point_lgbm|prepositioned": "LightGBM point forecast",
  "point_median|prepositioned": "Our median only",
  "dist_copula|prepositioned": "Our forecast range",
  "wait_and_see|recourse": "Hold every crew back",
  "dist_copula|recourse": "Our range, holding crews back",
};

function FigResults({ results, compact = false }: { results: Results; compact?: boolean }) {
  const r = results["2024"];
  const levels = Object.keys(PLAN_LABEL)
    .map((k) => r.levels.find((l) => l.plan === k && l.share === 1)!)
    .filter(Boolean)
    .sort((a, b) => b.pct - a.pct);
  const max = Math.max(...levels.map((l) => l.hi));
  const W = 460;
  const x = (v: number) => 176 + (v / max) * (W - 176 - 56);
  const pairs = [
    { model: "dist_copula|prepositioned", reference: "point_median|prepositioned", label: "Range vs its own median, all placed" },
    { model: "dist_copula|prepositioned", reference: "point_lgbm|prepositioned", label: "Range vs LightGBM, all placed" },
    { model: "dist_copula|recourse", reference: "wait_and_see|recourse", label: "Range vs no forecast, holding back" },
  ];
  return (
    <figure className="fig-card">
      <figcaption>
        <b>2024 test year · {r.n_storms} storms</b>
        <span className="muted">customer-hours lost beyond the hindsight plan, with 95% storm intervals</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${levels.length * 30 + 10}`} width="100%">
        {levels.map((l, i) => (
          <g key={l.plan} transform={`translate(0,${i * 30 + 16})`}>
            <text x={0} y={4} className="f-small">
              {PLAN_LABEL[l.plan]}
            </text>
            <line x1={x(0)} x2={x(l.pct)} y1={0} y2={0} stroke={PLAN_COLOR[l.plan] ?? "var(--text-2)"} strokeWidth={6} strokeLinecap="round" className="f-draw" />
            <line x1={x(l.lo)} x2={x(l.hi)} y1={0} y2={0} stroke="var(--text-1)" strokeWidth={1.2} />
            <line x1={x(l.lo)} x2={x(l.lo)} y1={-4} y2={4} stroke="var(--text-1)" strokeWidth={1.2} />
            <line x1={x(l.hi)} x2={x(l.hi)} y1={-4} y2={4} stroke="var(--text-1)" strokeWidth={1.2} />
            <text x={W} y={4} textAnchor="end" className="f-lab num">
              {l.pct.toFixed(1)}%
            </text>
          </g>
        ))}
      </svg>
      {!compact && (
        <div className="f-gaps">
          <div className="f-gaps-head muted">Relative difference by crew budget (negative: ours better; bold: clear at 95%)</div>
          <table>
            <thead>
              <tr>
                <th />
                {[0.25, 0.5, 1, 2, 4].map((s) => (
                  <th key={s} className="num">
                    {s === 0.25 ? "¼×" : s === 0.5 ? "½×" : `${s}×`}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {pairs.map((p) => (
                <tr key={p.label}>
                  <td>{p.label}</td>
                  {[0.25, 0.5, 1, 2, 4].map((s) => {
                    const g = r.gaps.find((x) => x.model === p.model && x.reference === p.reference && x.share === s);
                    const clear = g?.verdict !== "no clear difference";
                    return (
                      <td key={s} className="num" data-clear={clear ? "true" : undefined} title={g ? `95% storm interval: ${g.lo.toFixed(1)}% to ${g.hi.toFixed(1)}%` : undefined}>
                        {g ? `${g.rel > 0 ? "+" : g.rel < 0 ? "−" : ""}${Math.abs(g.rel).toFixed(1)}%` : "–"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="f-note muted">Crew budget: ¼× is scarce, 4× plentiful, relative to what our median forecast needs.</p>
        </div>
      )}
    </figure>
  );
}
