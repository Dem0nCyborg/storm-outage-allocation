import { useMemo } from "react";
import { MODELLED, ORACLE, STATE_NAME, type Manifest, type StormRow } from "../lib/data";
import { PLAN_COLOR, totalRegret } from "../lib/plans";
import { go, useUI } from "../lib/store";
import { Segmented } from "./Segmented";

export function UsIntro({ storms, manifest }: { storms: StormRow[]; manifest: Manifest }) {
  const year = useUI((s) => s.year);
  const set = useUI((s) => s.set);
  const hoverState = useUI((s) => s.hoverState);
  const tr = useMemo(() => totalRegret(storms, year, manifest), [storms, year, manifest]);
  const rows = manifest.plans
    .filter((p) => p.key !== ORACLE)
    .map((p) => ({ ...p, v: tr.pct[p.key] ?? 0 }))
    .sort((a, b) => b.v - a.v);
  const max = Math.max(...rows.map((r) => r.v), 1);

  return (
    <section className="us-intro" aria-labelledby="us-title">
      <div className="us-copy">
        <h1 id="us-title">Where should repair crews wait out a storm?</h1>
        <p>
          Utilities place mutual-aid crews from one predicted outage number per county. We forecast a
          range for every county and place crews against it. Pick a state to replay its storms.
        </p>
        <div className="state-picks" role="group" aria-label="Modelled states">
          {MODELLED.map((s) => (
            <button
              key={s}
              className="chip-btn"
              data-hover={hoverState === s ? "true" : undefined}
              onPointerEnter={() => set({ hoverState: s })}
              onPointerLeave={() => set({ hoverState: null })}
              onClick={() => go({ state: s, storm: null })}
            >
              {STATE_NAME[s]}
            </button>
          ))}
        </div>
        <p className="fineprint">Other states are greyed out: the storm, weather and outage models cover these three only.</p>
      </div>

      <figure className="us-result">
        <figcaption>
          <div className="fig-head">
            <span>Customer-hours lost beyond the hindsight plan</span>
            <Segmented
              label="Year"
              value={String(year)}
              onChange={(v) => set({ year: Number(v) })}
              options={[
                { v: "2023", label: "2023" },
                { v: "2024", label: "2024 test" },
              ]}
              size="sm"
            />
          </div>
          <span className="fig-sub">
            {tr.n} storms in {year}
            {year === 2024 ? ", held out until the final test" : ", validation year"}. Crews equal to what the
            forecast median needs.
          </span>
        </figcaption>
        <ul className="hbars">
          {rows.map((r) => (
            <li key={r.key}>
              <span className="hb-label">{r.label}</span>
              <span className="hb-track">
                <span className="hb-bar" style={{ transform: `scaleX(${r.v / max})`, background: PLAN_COLOR[r.key] }} />
              </span>
              <span className="hb-val num">{r.v.toFixed(1)}%</span>
            </li>
          ))}
        </ul>
      </figure>
    </section>
  );
}
