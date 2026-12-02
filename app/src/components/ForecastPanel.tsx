import { useEffect, useMemo, useRef } from "react";
import type { Geo } from "../lib/geo";
import type { Clock, StormModel } from "../lib/playback";
import { pct } from "../lib/format";
import { useUI } from "../lib/store";
import { openExplain, Term } from "./Explain";

// County forecast vs actual. The bar is the forecast range (Phase 3 quantiles: 5–95% light,
// 25–75% darker, median tick), the diamond is LightGBM's point forecast, and the white dot is the
// actual outage so far (running maximum), which settles at the county's actual peak.

const LO = Math.log10(0.0005);
const pos = (v: number) => (100 * (Math.log10(Math.max(v, 0.0005)) - LO)) / -LO;
const TICKS = [0.001, 0.01, 0.1, 1];
const TICK_LABEL = ["0.1%", "1%", "10%", ""];

export function ForecastPanel({ model, clock, geo }: { model: StormModel; clock: Clock; geo: Geo }) {
  const f = model.file;
  const focus = useUI((s) => s.focus);
  const set = useUI((s) => s.set);
  const ti = (t: number) => f.taus.indexOf(t);
  const rows = useMemo(() => {
    const q = f.counties.q;
    return f.counties.fips
      .map((fips, c) => ({
        c,
        fips,
        name: geo.county.get(fips)?.p.name ?? fips,
        state: fips.startsWith("34") ? "NJ" : fips.startsWith("36") ? "NY" : "PA",
        q05: q[ti(0.05)][c],
        q25: q[ti(0.25)][c],
        q50: q[ti(0.5)][c],
        q75: q[ti(0.75)][c],
        q95: q[ti(0.95)][c],
        lgbm: f.counties.lgbm[c],
        peak: f.counties.actual_peak[c],
      }))
      .sort((a, b) => b.q50 - a.q50);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [f, geo]);

  const dots = useRef<(HTMLSpanElement | null)[]>([]);
  const vals = useRef<(HTMLSpanElement | null)[]>([]);
  const rowEls = useRef<(HTMLLIElement | null)[]>([]);
  const summary = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const lastState = new Array(rows.length).fill("");
    return clock.on((t) => {
      const i = Math.min(Math.floor(t), model.slots - 1);
      let peaked = 0;
      let inside = 0;
      rows.forEach((r, k) => {
        const done = t >= model.peakSlot[r.c];
        const v = done ? r.peak : model.runMax[r.c][i];
        const d = dots.current[k];
        if (d) d.style.transform = `translateX(${pos(v).toFixed(2)}%)`;
        let st = "rising";
        if (done) {
          peaked++;
          st = r.peak > r.q95 ? "above" : r.peak < r.q05 ? "below" : "inside";
          if (st === "inside") inside++;
        }
        const vEl = vals.current[k];
        if (vEl) vEl.textContent = pct(v);
        if (st !== lastState[k]) {
          rowEls.current[k]?.setAttribute("data-status", st);
          lastState[k] = st;
        }
      });
      if (summary.current)
        summary.current.textContent =
          peaked === 0
            ? `No county has peaked yet`
            : `${peaked} of ${rows.length} counties have peaked · ${inside} inside the 5–95% range`;
    });
  }, [clock, model, rows]);

  return (
    <aside className="panel forecast" aria-labelledby="fc-title">
      <div className="panel-head">
        <h2 id="fc-title">County forecast vs actual</h2>
        <p className="muted live" aria-live="off">
          <span ref={summary} />
        </p>
        <Legend />
      </div>
      <div className="fc-axis" aria-hidden="true">
        <span />
        <span className="fc-ticks">
          {TICKS.map((t, i) => (
            <span key={t} style={{ left: `${pos(t)}%` }}>
              {TICK_LABEL[i]}
            </span>
          ))}
        </span>
        <span />
      </div>
      <ol className="fc-list">
        {rows.map((r, k) => (
          <li
            key={r.fips}
            ref={(el) => void (rowEls.current[k] = el)}
            className="fc-row"
            data-explainable="true"
            role="button"
            tabIndex={0}
            aria-label={`${r.name}: explain`}
            onClick={(e) => openExplain({ kind: "county", fips: r.fips }, e.currentTarget)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                openExplain({ kind: "county", fips: r.fips }, e.currentTarget);
              }
            }}
            data-focus={focus === r.fips ? "true" : undefined}
            onPointerEnter={() => set({ focus: r.fips })}
            onPointerLeave={() => set({ focus: null })}
          >
            <span className="fc-name">
              {r.name}
              <span className="muted"> {r.state}</span>
            </span>
            <span
              className="fc-track"
              title={`Forecast median ${pct(r.q50)}, 5–95% ${pct(r.q05)}–${pct(r.q95)}; LightGBM ${pct(r.lgbm)}; actual peak ${pct(r.peak)}`}
            >
              {TICKS.map((t) => (
                <span key={t} className="fc-grid" style={{ left: `${pos(t)}%` }} />
              ))}
              <span className="fc-r90" style={{ left: `${pos(r.q05)}%`, width: `${pos(r.q95) - pos(r.q05)}%` }} />
              <span className="fc-r50" style={{ left: `${pos(r.q25)}%`, width: `${pos(r.q75) - pos(r.q25)}%` }} />
              <span className="fc-med" style={{ left: `${pos(r.q50)}%` }} />
              <span className="fc-lgbm" style={{ left: `${pos(r.lgbm)}%` }} />
              <span className="fc-dot-rail">
                <span className="fc-dot" ref={(el) => void (dots.current[k] = el)} />
              </span>
            </span>
            <span className="fc-val num">
              <span ref={(el) => void (vals.current[k] = el)} />
              <span className="fc-tag" />
            </span>
          </li>
        ))}
      </ol>
    </aside>
  );
}

function Legend() {
  return (
    <div className="fc-legend" aria-label="Legend">
      <span className="lg">
        <svg width="34" height="12" aria-hidden="true">
          <rect x="0" y="3" width="34" height="6" rx="3" fill="var(--ours)" opacity="0.32" />
          <rect x="10" y="3" width="14" height="6" rx="1" fill="var(--ours)" opacity="0.75" />
          <rect x="16" y="1" width="2" height="10" rx="1" fill="var(--text-1)" />
        </svg>
        <Term id="range">Our range: 5–95%, 25–75%, median</Term>
      </span>
      <span className="lg">
        <svg width="12" height="12" aria-hidden="true">
          <rect x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)" fill="var(--lgbm)" />
        </svg>
        <Term id="lightgbm">LightGBM point forecast</Term>
      </span>
      <span className="lg">
        <svg width="12" height="12" aria-hidden="true">
          <circle cx="6" cy="6" r="4.5" fill="var(--ink)" stroke="var(--surface-1)" strokeWidth="2" />
        </svg>
        Actual, so far
      </span>
    </div>
  );
}
