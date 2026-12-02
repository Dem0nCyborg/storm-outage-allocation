import { useEffect, useMemo, useRef, useState } from "react";
import { attachCamera, flyTo, onZoom } from "../lib/camera";
import { loadStorm, type StormRow } from "../lib/data";
import { union, type Geo } from "../lib/geo";
import type { Layout } from "../lib/layout";
import { outBin, type Clock, type StormModel } from "../lib/playback";
import { go, useUI } from "../lib/store";
import { int, pct } from "../lib/format";
import { hideTip, moveTip, showTip } from "./Tooltip";
import { openExplain } from "./Explain";

interface Props {
  geo: Geo;
  storms: StormRow[];
  layout: Layout;
  model: StormModel | null;
  clock: Clock | null;
}

export function MapStage({ geo, storms, layout, model, clock }: Props) {
  const gRef = useRef<SVGGElement>(null);
  const labelRefs = useRef<Map<string, SVGGElement>>(new Map());
  const countyRefs = useRef<Map<string, SVGPathElement>>(new Map());
  const route = useUI((s) => s.route);
  const hoverStorm = useUI((s) => s.hoverStorm);
  const focus = useUI((s) => s.focus);
  const year = useUI((s) => s.year);
  const hoverState = useUI((s) => s.hoverState);
  const first = useRef(true);
  const kRef = useRef(1);
  const nowRefs = useRef<(SVGGElement | null)[]>([]);
  const placeNow = useRef<() => void>(() => {});
  const [hoverFips, setHoverFips] = useState<Set<string>>(new Set());

  const view = route.storm ? "storm" : route.state ? "state" : "us";
  const stormFips = useMemo(() => new Set(model?.file.counties.fips ?? []), [model]);
  const countsByState = useMemo(() => {
    const m: Record<string, Record<number, number>> = {};
    for (const s of storms) for (const st of s.states) ((m[st] ??= {})[s.year] = (m[st][s.year] ?? 0) + 1);
    return m;
  }, [storms]);

  useEffect(() => {
    attachCamera(gRef.current);
    const off = onZoom((k) => {
      kRef.current = k;
      placeNow.current();
      labelRefs.current.forEach((g, abbr) => {
        const s = geo.stateByAbbr.get(abbr)!;
        g.setAttribute("transform", `translate(${s.centroid[0]},${s.centroid[1]}) scale(${1 / k})`);
      });
    });
    return () => void off();
  }, [geo]);

  // Camera: fly to the US, a state, or the storm's counties.
  const stormReady = !!(route.storm && model?.file.id === route.storm);
  useEffect(() => {
    let box = geo.usBBox;
    let safe = layout.safe.us;
    let pad = 1.04;
    if (route.state && !(route.storm && stormReady)) {
      box = geo.stateByAbbr.get(route.state)!.bbox;
      safe = layout.safe.state;
      pad = 1.1;
    }
    if (route.storm && stormReady && model) {
      box = union(model.file.counties.fips.map((f) => geo.county.get(f)!.bbox));
      safe = layout.safe.storm;
      pad = 1.28;
    }
    if (route.storm && !stormReady) return; // wait for the storm file, then fly once
    flyTo(box, safe, { animate: !first.current, pad });
    first.current = false;
  }, [route.state, route.storm, stormReady, layout, geo, model]);

  // Highlight the counties of the storm under the pointer in the storm list.
  useEffect(() => {
    let live = true;
    if (!hoverStorm) {
      setHoverFips(new Set());
      return;
    }
    loadStorm(hoverStorm).then((s) => live && setHoverFips(new Set(s.counties.fips)), () => {});
    return () => void (live = false);
  }, [hoverStorm]);

  // Playback: write each storm county's fill straight to the DOM.
  useEffect(() => {
    if (!model || !clock) return;
    const els = model.file.counties.fips.map((f) => countyRefs.current.get(f) ?? null);
    const last = new Int8Array(model.n).fill(-2);
    const cust = model.file.counties.customers;
    let shown: { c: number; v: number }[] = [];
    let shownKey = "";
    // Place the "hardest hit now" labels at their counties, counter-scaled to stay 12px on
    // screen, nudged apart when they would overlap.
    placeNow.current = () => {
      const k = kRef.current;
      const boxes: [number, number, number, number][] = [];
      nowRefs.current.forEach((g, j) => {
        if (!g) return;
        const it = shown[j];
        if (!it) {
          g.setAttribute("data-on", "false");
          return;
        }
        const [cx, cy] = geo.county.get(model.file.counties.fips[it.c])!.centroid;
        const w = Number(g.dataset.w || 80);
        let sx = cx * k;
        let sy = cy * k;
        for (let tries = 0; tries < 4; tries++) {
          const hit = boxes.find(([bx, by, bw]) => Math.abs(bx - sx) < (bw + w) / 2 + 4 && Math.abs(by - sy) < 24);
          if (!hit) break;
          sy = hit[1] + 26;
        }
        boxes.push([sx, sy, w, 22]);
        g.setAttribute("transform", `translate(${(sx / k).toFixed(2)},${(sy / k).toFixed(2)}) scale(${1 / k})`);
        g.setAttribute("data-on", "true");
      });
    };
    const off = clock.on((t) => {
      const i = Math.min(Math.floor(t), model.slots - 1);
      const now: { c: number; v: number }[] = [];
      for (let c = 0; c < model.n; c++) {
        const v = model.frac[c][i];
        if (v >= 100) now.push({ c, v });
      }
      now.sort((a, b) => b.v * cust[b.c] - a.v * cust[a.c]);
      shown = now.slice(0, 3);
      const key = shown.map((x) => `${x.c}:${Math.round(x.v / 10)}`).join("|");
      if (key !== shownKey) {
        shownKey = key;
        shown.forEach((x, j) => {
          const g = nowRefs.current[j];
          if (!g) return;
          const name = geo.county.get(model.file.counties.fips[x.c])!.p.name;
          const tn = g.querySelector<SVGTextElement>(".nl-name")!;
          const tv = g.querySelector<SVGTextElement>(".nl-val")!;
          tn.textContent = name;
          tv.textContent = pct(x.v / 10_000);
          const wn = tn.getComputedTextLength();
          tv.setAttribute("x", String(-((wn + tv.getComputedTextLength() + 6) / 2) + wn + 6));
          tn.setAttribute("x", String(-((wn + tv.getComputedTextLength() + 6) / 2)));
          const w = wn + tv.getComputedTextLength() + 6 + 20;
          g.dataset.w = String(w);
          const r = g.querySelector("rect")!;
          r.setAttribute("x", String(-w / 2));
          r.setAttribute("width", String(w));
        });
        placeNow.current();
      }
      for (let c = 0; c < model.n; c++) {
        const v = model.frac[c][i];
        const b = v < 0 ? -1 : outBin(v / 10_000);
        if (b !== last[c] && els[c]) {
          els[c]!.style.fill = b < 0 ? "url(#nodata)" : `var(--out-${b})`;
          last[c] = b;
        }
      }
    });
    return () => {
      off();
      shown = [];
      placeNow.current();
      placeNow.current = () => {};
      els.forEach((e) => e && (e.style.fill = ""));
    };
  }, [model, clock, geo]);

  const countyTip = (fips: string, e: React.PointerEvent) => {
    const c = geo.county.get(fips)!;
    const title = `${c.p.name}, ${c.p.state}`;
    if (model && clock && stormFips.has(fips)) {
      const k = model.file.counties.fips.indexOf(fips);
      const i = Math.min(Math.floor(clock.t), model.slots - 1);
      const v = model.frac[k][i];
      const q = model.file.counties.q;
      const ti = (t: number) => model.file.taus.indexOf(t);
      showTip(
        {
          title,
          rows: [
            ["Out now", v < 0 ? "no data" : `${pct(v / 1e4)} · ${int((v / 1e4) * c.p.customers)}`],
            ["Actual peak", pct(model.file.counties.actual_peak[k])],
            ["Forecast median", pct(q[ti(0.5)][k])],
            ["Forecast 5–95%", `${pct(q[ti(0.05)][k])} – ${pct(q[ti(0.95)][k])}`],
          ],
        },
        e.clientX,
        e.clientY,
      );
    } else showTip({ title, rows: [["Customers", int(c.p.customers)]] }, e.clientX, e.clientY);
  };

  return (
    <svg className="map" data-view={view} width={layout.W} height={layout.H} aria-label="Map" role="img">
      <defs>
        <pattern id="nodata" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill="var(--map-nodata)" />
          <line x1="0" y1="0" x2="0" y2="6" stroke="var(--text-3)" strokeWidth="1" opacity="0.6" />
        </pattern>
      </defs>
      <g ref={gRef}>
        <g className="states">
          {geo.states.map((s) => {
            const abbr = s.p.abbr;
            const on = s.p.modelled && abbr;
            const active = on && route.state === abbr;
            return (
              <path
                key={s.id}
                d={s.d}
                className="st"
                data-modelled={on ? "true" : "false"}
                data-active={active ? "true" : "false"}
                tabIndex={on && view === "us" ? 0 : -1}
                role={on ? "button" : undefined}
                aria-label={on ? `${s.p.name}: open storms` : undefined}
                onPointerEnter={(e) => {
                  if (view !== "us") return;
                  if (on) useUI.getState().set({ hoverState: abbr });
                  const c = on ? countsByState[abbr!] : null;
                  showTip(
                    on
                      ? {
                          title: s.p.name,
                          rows: [
                            ["2024 storms (test)", String(c?.[2024] ?? 0)],
                            ["2023 storms", String(c?.[2023] ?? 0)],
                          ],
                          note: "Click to zoom in",
                        }
                      : { title: s.p.name, note: "Not modelled. The forecasts cover New Jersey, New York and Pennsylvania." },
                    e.clientX,
                    e.clientY,
                  );
                }}
                onPointerMove={(e) => view === "us" && moveTip(e.clientX, e.clientY)}
                onPointerLeave={() => {
                  useUI.getState().set({ hoverState: null });
                  hideTip();
                }}
                onClick={() => {
                  if (!on) return;
                  hideTip();
                  go({ state: abbr!, storm: null });
                }}
                onKeyDown={(e) => {
                  if (on && (e.key === "Enter" || e.key === " ")) {
                    e.preventDefault();
                    go({ state: abbr!, storm: null });
                  }
                }}
              />
            );
          })}
        </g>
        <g className="counties">
          {geo.counties.map((c) => {
            const inStorm = stormFips.has(c.id);
            return (
              <path
                key={c.id}
                ref={(el) => void (el ? countyRefs.current.set(c.id, el) : countyRefs.current.delete(c.id))}
                d={c.d}
                className="co"
                data-state={c.p.state}
                data-in-state={route.state === c.p.state || (view === "storm" && inStorm) ? "true" : "false"}
                data-in-storm={view === "storm" && stormReady ? String(inStorm) : undefined}
                data-hl={hoverFips.has(c.id) ? "true" : undefined}
                data-focus={focus === c.id ? "true" : undefined}
                onPointerEnter={(e) => view !== "us" && countyTip(c.id, e)}
                onPointerMove={(e) => view !== "us" && moveTip(e.clientX, e.clientY)}
                onPointerLeave={() => {
                  hideTip();
                  if (useUI.getState().focus === c.id) useUI.getState().set({ focus: null });
                }}
                onPointerDown={() => view === "storm" && inStorm && useUI.getState().set({ focus: c.id })}
                onClick={(e) => {
                  if (view === "storm" && inStorm) {
                    hideTip();
                    return openExplain({ kind: "county", fips: c.id }, e.currentTarget);
                  }
                  if (view === "us") go({ state: c.p.state, storm: null });
                  else if (route.state !== c.p.state && view === "state") go({ state: c.p.state, storm: null });
                }}
              />
            );
          })}
        </g>
        <g className="state-lines" aria-hidden="true">
          {geo.states.map((st) => (
            <path key={st.id} d={st.d} data-modelled={st.p.modelled ? "true" : "false"} />
          ))}
        </g>
        <g className="now-labels" aria-hidden="true">
          {[0, 1, 2].map((j) => (
            <g key={j} ref={(el) => void (nowRefs.current[j] = el)} data-on="false" className="nl">
              <rect y={-11} height={22} rx={11} />
              <text className="nl-name" y={4} />
              <text className="nl-val" y={4} />
            </g>
          ))}
        </g>
        <g className="state-labels" aria-hidden="true">
          {(["NY", "PA", "NJ"] as const).map((abbr) => {
            const n = countsByState[abbr]?.[year] ?? 0;
            const dx = abbr === "NJ" ? (layout.compact ? 14 : 34) : 0;
            return (
              <g
                key={abbr}
                ref={(el) => void (el ? labelRefs.current.set(abbr, el) : labelRefs.current.delete(abbr))}
                data-hover={hoverState === abbr ? "true" : undefined}
              >
                {abbr === "NJ" && <line x1={4} y1={0} x2={dx - 6} y2={0} className="lbl-leader" />}
                <text x={dx} y={-2} className="lbl-abbr" textAnchor={abbr === "NJ" ? "start" : "middle"}>
                  {abbr}
                </text>
                <text x={dx} y={13} className="lbl-sub" textAnchor={abbr === "NJ" ? "start" : "middle"}>
                  {n} storms
                </text>
              </g>
            );
          })}
        </g>
      </g>
    </svg>
  );
}

