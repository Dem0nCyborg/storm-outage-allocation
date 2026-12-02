import { useEffect, useMemo, useRef, useState } from "react";
import { area, curveMonotoneX } from "d3-shape";
import { plansAt, type Manifest, ORACLE } from "../lib/data";
import type { Geo } from "../lib/geo";
import { customerHours, SPEEDS, type Clock, type StormModel } from "../lib/playback";
import { dateTime, int } from "../lib/format";
import { PLAN_COLOR, SHORT, holdsBack } from "../lib/plans";
import { useUI } from "../lib/store";
import { Pause, Play, Replay } from "./Icons";
import { Segmented } from "./Segmented";
import { openExplain, Term } from "./Explain";

const SHARE_LABEL: Record<string, string> = { "0.25": "¼×", "0.5": "½×", "1": "1×", "2": "2×", "4": "4×" };

export function Dock({ model, clock, manifest, geo }: { model: StormModel; clock: Clock; manifest: Manifest; geo: Geo }) {
  const share = useUI((s) => s.share);
  const set = useUI((s) => s.set);
  const blk = plansAt(model.file, share);
  const groups = [
    { label: "All crews placed before the storm", keys: ["dist_copula|prepositioned", "point_lgbm|prepositioned", "population|prepositioned"] },
    { label: "Crews held back until the peaks are known", keys: ["dist_copula|recourse", "wait_and_see|recourse"] },
    { label: "Reference", keys: [ORACLE] },
  ];
  const meta = Object.fromEntries(manifest.plans.map((p) => [p.key, p]));
  const maxFinal = Math.max(...Object.values(blk.plans).map((p) => p.damage), 1);

  return (
    <section className="dock" aria-label="Playback and crew plans">
      <Transport model={model} clock={clock} />
      <div className="dock-plans">
        <div className="budget">
          <div className="budget-text">
            <span className="label">
              <Term id="crews">Mutual-aid crews</Term>
            </span>
            <span className="muted">
              <b className="num">{int(blk.budget)}</b> crews · 1× is what our median forecast needs
            </span>
          </div>
          <Segmented
            label="Crews available"
            value={String(share)}
            onChange={(v) => set({ share: Number(v) })}
            options={manifest.budget_shares.map((s) => ({
              v: String(s),
              label: SHARE_LABEL[String(s)] ?? `${s}×`,
              title: s < 1 ? "Crews are scarce" : s > 1 ? "Crews are plentiful" : "Headline setting",
            }))}
          />
        </div>
        <div className="plan-groups">
          {groups.map((g) => (
            <div key={g.label} className="plan-group" data-n={g.keys.length}>
              <div className="group-label">{g.label}</div>
              <div className="plan-row">
                {g.keys.map((k) => (
                  <PlanCard
                    key={k}
                    k={k}
                    label={meta[k]?.label ?? k}
                    model={model}
                    clock={clock}
                    geo={geo}
                    share={share}
                    maxFinal={maxFinal}
                  />
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

function Transport({ model, clock }: { model: StormModel; clock: Clock }) {
  const [playing, setPlaying] = useState(clock.playing);
  const [speed, setSpeed] = useState(clock.speed);
  const timeRef = useRef<HTMLSpanElement>(null);
  const headRef = useRef<SVGGElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);
  const H = 44;

  useEffect(() => clock.onState(() => (setPlaying(clock.playing), setSpeed(clock.speed))), [clock]);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(200, e.contentRect.width)));
    if (wrap.current) ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);
  const x = (slot: number) => (slot / model.horizon) * w;
  useEffect(
    () =>
      clock.on((t) => {
        if (timeRef.current) timeRef.current.textContent = dateTime(new Date(model.t0 + t * model.stepMs));
        headRef.current?.setAttribute("transform", `translate(${((t / model.horizon) * w).toFixed(1)},0)`);
      }),
    [clock, model, w],
  );

  const d = useMemo(() => {
    const pts = Array.from(model.total, (v, i) => [i, v] as [number, number]);
    return (
      area<[number, number]>()
        .x((p) => x(p[0]))
        .y0(H)
        .y1((p) => H - 4 - (p[1] / (model.totalMax || 1)) * (H - 8))
        .curve(curveMonotoneX)(pts) ?? ""
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, w]);

  const seekFrom = (e: React.PointerEvent) => {
    const r = wrap.current!.getBoundingClientRect();
    clock.seek(((e.clientX - r.left) / r.width) * model.horizon);
  };
  const ended = !playing && clock.t >= model.horizon;

  return (
    <div className="transport">
      <button
        className="play"
        onClick={() => clock.toggle()}
        aria-label={playing ? "Pause storm (Space)" : "Play storm (Space)"}
        title={playing ? "Pause · Space" : "Play · Space"}
      >
        {playing ? <Pause size={18} /> : ended ? <Replay size={18} /> : <Play size={18} />}
      </button>
      <div className="t-time">
        <span ref={timeRef} className="num" />
        <span className="muted">
          customers out across the storm's counties <span className="kbd-hint"><kbd>←</kbd><kbd>→</kbd> 1 h</span>
        </span>
      </div>
      <div
        ref={wrap}
        className="scrub"
        role="slider"
        tabIndex={0}
        aria-label="Storm time"
        aria-valuemin={0}
        aria-valuemax={model.horizon}
        aria-valuenow={Math.round(clock.t)}
        onPointerDown={(e) => {
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
          clock.pause();
          seekFrom(e);
        }}
        onPointerMove={(e) => e.buttons === 1 && seekFrom(e)}
      >
        <svg width={w} height={H} aria-hidden="true">
          <rect x={x(model.firstEvent)} y={0} width={Math.max(2, x(model.lastEvent) - x(model.firstEvent))} height={H} className="sc-events" />
          {model.horizon > model.slots && (
            <rect x={x(model.slots)} y={0} width={w - x(model.slots)} height={H} className="sc-model-only" />
          )}
          <path d={d} className="sc-area" />
          <line x1={x(model.dispatchSlot)} x2={x(model.dispatchSlot)} y1={0} y2={H} className="sc-dispatch" />
          <g ref={headRef}>
            <line x1={0} x2={0} y1={-2} y2={H + 2} className="sc-head" />
            <circle cx={0} cy={-2} r={4} className="sc-knob" />
          </g>
        </svg>
        <div className="sc-labels" aria-hidden="true">
          {x(model.dispatchSlot) - x(model.firstEvent) > 112 && (
            <span style={{ left: x(model.firstEvent) }}>NOAA storm reports</span>
          )}
          <span style={{ left: x(model.dispatchSlot) }} className="sc-l-dispatch">
            all peaks in · held-back crews sent
          </span>
          {model.horizon > model.slots && x(model.slots) - x(model.dispatchSlot) > 190 && (
            <span style={{ left: x(model.slots) }}>observed data ends · modelled restoration only</span>
          )}
        </div>
      </div>
      <Segmented
        label="Speed"
        size="sm"
        value={String(speed)}
        onChange={(v) => clock.setSpeed(Number(v))}
        options={SPEEDS.map((s) => ({ v: String(s.v), label: s.label, title: s.hint }))}
      />
    </div>
  );
}

const CREW_EDGES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4];
const crewAlpha = (share: number) => {
  if (share <= 0.0005) return 0;
  let b = 0;
  while (b < CREW_EDGES.length && share >= CREW_EDGES[b]) b++;
  return 0.22 + (0.78 * b) / CREW_EDGES.length;
};

function PlanCard({
  k,
  label,
  model,
  clock,
  geo,
  share,
  maxFinal,
}: {
  k: string;
  label: string;
  model: StormModel;
  clock: Clock;
  geo: Geo;
  share: number;
  maxFinal: number;
}) {
  const blk = plansAt(model.file, share);
  const p = blk.plans[k];
  const B = blk.budget;
  const W = 148;
  const Hm = 78;
  const shapes = geo.local(model.file.counties.fips, W, Hm, 6);
  const numRef = useRef<HTMLSpanElement>(null);
  const unitRef = useRef<HTMLSpanElement>(null);
  const barRef = useRef<HTMLSpanElement>(null);
  const pathRefs = useRef<(SVGPathElement | null)[]>([]);
  const reserveRef = useRef<HTMLSpanElement>(null);
  const hb = holdsBack(k);
  const color = PLAN_COLOR[k];

  useEffect(() => {
    let sentShown: boolean | null = null;
    const firstPeak = Math.min(...model.peakSlot);
    return clock.on((t) => {
      const v = customerHours(model, p, t);
      const started = t >= firstPeak;
      if (numRef.current) numRef.current.textContent = started ? int(v) : "–";
      if (unitRef.current) unitRef.current.dataset.started = String(started);
      if (barRef.current) barRef.current.style.transform = `scaleX(${Math.max(0.002, v / maxFinal).toFixed(4)})`;
      const sent = hb && t >= model.dispatchSlot;
      if (sent !== sentShown) {
        sentShown = sent;
        model.file.counties.fips.forEach((_, c) => {
          const crews = p.x[c] + (sent ? p.sent[c] : 0);
          const el = pathRefs.current[c];
          const a = B > 0 ? crewAlpha(crews / B) : 0;
          if (el) el.style.fill = `color-mix(in oklab, var(--plan) ${Math.round(a * 100)}%, var(--surface-3))`;
        });
        if (reserveRef.current) reserveRef.current.dataset.sent = String(sent);
      }
    });
  }, [clock, model, p, B, hb, maxFinal]);

  const reservePct = B > 0 ? Math.round((100 * p.reserve) / B) : 0;
  return (
    <article
      className="plan"
      data-plan={k}
      data-oracle={k === ORACLE ? "true" : undefined}
      data-explainable="true"
      style={{ ["--plan" as string]: color }}
      role="button"
      tabIndex={0}
      aria-label={`${label}: explain this plan`}
      onClick={(e) => openExplain({ kind: "plan", key: k }, e.currentTarget)}
      onKeyDown={(e) => {
        if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          openExplain({ kind: "plan", key: k }, e.currentTarget);
        }
      }}
    >
      <header>
        <span className="plan-key" aria-hidden="true" />
        <h3 title={label}>
          <span className="long">{label}</span>
          <span className="short">{SHORT[k] ?? label}</span>
        </h3>
      </header>
      <svg className="plan-map" width={W} height={Hm} viewBox={`0 0 ${W} ${Hm}`} role="img" aria-label={`Crews placed by ${label}`}>
        {shapes.map((s, c) => (
          <path key={s.fips} d={s.d} ref={(el) => void (pathRefs.current[c] = el)} className="pm-county" />
        ))}
      </svg>
      <div className="plan-num">
        <span ref={numRef} className="num big" />
        <span ref={unitRef} className="muted unit" data-started="false">
          <span className="u-on">
            <Term id="customer_hours">customer-hours, modelled</Term>
          </span>
          <span className="u-off">starts at the first county's peak</span>
        </span>
      </div>
      <span className="plan-bar" aria-hidden="true">
        <span ref={barRef} />
      </span>
      <footer>
        {k === ORACLE ? (
          <span className="muted">knows the actual outage</span>
        ) : (
          <span className="regret">
            <b className="num">+{p.regret_pct.toFixed(1)}%</b>{" "}
            <span className="muted">
              <Term id="hindsight">vs hindsight</Term>
            </span>
          </span>
        )}
        {hb && (
          <span ref={reserveRef} className="reserve" data-sent="false" title="Crews kept back and sent once every county's peak is known">
            {reservePct}% held
          </span>
        )}
      </footer>
    </article>
  );
}

