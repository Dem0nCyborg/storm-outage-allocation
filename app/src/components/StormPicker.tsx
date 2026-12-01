import { useMemo, useRef } from "react";
import { prefetchStorm, STATE_NAME, type StormRow } from "../lib/data";
import { FAMILY_LABEL, count, date, day, int, short } from "../lib/format";
import { go, useUI } from "../lib/store";
import { Segmented } from "./Segmented";
import { hideTip, moveTip, showTip } from "./Tooltip";

const FAMILIES = ["convective", "wind", "winter"];

export function StormPicker({ storms, counties }: { storms: StormRow[]; counties: number }) {
  const route = useUI((s) => s.route);
  const year = useUI((s) => s.year);
  const family = useUI((s) => s.family);
  const sort = useUI((s) => s.sort);
  const hoverStorm = useUI((s) => s.hoverStorm);
  const set = useUI((s) => s.set);
  const st = route.state!;
  const listRef = useRef<HTMLOListElement>(null);

  const inState = useMemo(() => storms.filter((s) => s.states.includes(st) && s.year === year), [storms, st, year]);
  const famCount = useMemo(() => {
    const c: Record<string, number> = {};
    for (const s of inState) c[s.family] = (c[s.family] ?? 0) + 1;
    return c;
  }, [inState]);
  const shown = useMemo(() => {
    const r = inState.filter((s) => family === "all" || s.family === family);
    return sort === "size" ? [...r].sort((a, b) => b.out - a.out) : r;
  }, [inState, family, sort]);
  const maxOut = Math.max(1, ...inState.map((s) => s.out));

  const intent = (id: string | null) => {
    set({ hoverStorm: id });
    if (id) prefetchStorm(id);
  };

  return (
    <aside className="panel picker" aria-labelledby="picker-title">
      <div className="panel-head">
        <h2 id="picker-title">{STATE_NAME[st]}</h2>
        <p className="muted">
          {count(counties, "county", "counties")} modelled · {count(inState.length, "storm")} in {year}
        </p>
        <div className="row gap-2 wrap">
          <Segmented
            label="Year"
            value={String(year)}
            onChange={(v) => set({ year: Number(v), family: "all" })}
            options={[
              { v: "2023", label: "2023 · validation" },
              { v: "2024", label: "2024 · test (held out)" },
            ]}
          />
        </div>
      </div>

      <Timeline storms={inState} family={family} onIntent={intent} hover={hoverStorm} year={year} />

      <div className="picker-tools">
        <div className="chips" role="group" aria-label="Storm type">
          <button className="chip" aria-pressed={family === "all"} onClick={() => set({ family: "all" })}>
            All <span className="num">{inState.length}</span>
          </button>
          {FAMILIES.map((f) => (
            <button
              key={f}
              className="chip"
              aria-pressed={family === f}
              disabled={!famCount[f]}
              onClick={() => set({ family: f })}
            >
              {FAMILY_LABEL[f]} <span className="num">{famCount[f] ?? 0}</span>
            </button>
          ))}
        </div>
        <Segmented
          label="Sort"
          size="sm"
          value={sort}
          onChange={(v) => set({ sort: v as "date" | "size" })}
          options={[
            { v: "date", label: "Date" },
            { v: "size", label: "Size" },
          ]}
        />
      </div>

      {shown.length === 0 ? (
        <div className="empty">
          <p>
            No {FAMILY_LABEL[family]?.toLowerCase()} storms in {STATE_NAME[st]} in {year}.
          </p>
          <button className="btn" onClick={() => set({ family: "all" })}>
            Show all storm types
          </button>
        </div>
      ) : (
        <ol
          className="storm-list"
          ref={listRef}
          onPointerLeave={() => intent(null)}
          onKeyDown={(e) => {
            if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
            const items = [...(listRef.current?.querySelectorAll<HTMLButtonElement>("button.storm-row") ?? [])];
            const i = items.indexOf(document.activeElement as HTMLButtonElement);
            const n = items[Math.min(items.length - 1, Math.max(0, i + (e.key === "ArrowDown" ? 1 : -1)))];
            if (n) {
              e.preventDefault();
              n.focus();
            }
          }}
        >
          {shown.map((s) => (
            <li key={s.id}>
              <button
                className="storm-row"
                data-hover={hoverStorm === s.id ? "true" : undefined}
                onPointerEnter={() => intent(s.id)}
                onFocus={() => intent(s.id)}
                onClick={() => go({ state: st, storm: s.id })}
              >
                <span className="sr-date">
                  <b>{day(s.start)}</b>
                  <span className="muted">{new Date(s.start).toLocaleDateString("en-US", { weekday: "short", timeZone: "America/New_York" })}</span>
                </span>
                <span className="sr-main">
                  <span className="sr-type">{s.type}</span>
                  <span className="sr-meta muted">
                    {s.states.join(" · ")} · {count(s.n, "county", "counties")}
                  </span>
                </span>
                <span className="sr-out">
                  <span className="num">{short(s.out)}</span>
                  <span className="sr-bar" aria-hidden="true">
                    <span style={{ transform: `scaleX(${Math.max(0.02, s.out / maxOut)})` }} />
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}
      <p className="panel-foot muted">Customers out: the sum of each county's actual peak.</p>
    </aside>
  );
}

function Timeline({
  storms,
  family,
  onIntent,
  hover,
  year,
}: {
  storms: StormRow[];
  family: string;
  onIntent: (id: string | null) => void;
  hover: string | null;
  year: number;
}) {
  const W = 400;
  const lanes = FAMILIES;
  const laneH = 22;
  const left = 74;
  const H = lanes.length * laneH + 18;
  const t0 = Date.UTC(year, 0, 1);
  const t1 = Date.UTC(year + 1, 0, 1);
  const x = (iso: string) => left + ((Date.parse(iso) - t0) / (t1 - t0)) * (W - left - 6);
  const maxOut = Math.max(1, ...storms.map((s) => s.out));
  const r = (v: number) => 2 + 7 * Math.sqrt(v / maxOut);
  const months = Array.from({ length: 12 }, (_, m) => Date.UTC(year, m, 1));
  return (
    <div className="timeline">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${storms.length} storms across ${year}, by type`}>
        {months.map((m, i) => {
          const mx = left + ((m - t0) / (t1 - t0)) * (W - left - 6);
          return (
            <g key={m}>
              <line x1={mx} x2={mx} y1={0} y2={lanes.length * laneH} className="tl-grid" />
              {i % 2 === 0 && (
                <text x={mx + 2} y={H - 3} className="tl-month">
                  {new Date(m).toLocaleDateString("en-US", { month: "short", timeZone: "UTC" })}
                </text>
              )}
            </g>
          );
        })}
        {lanes.map((f, i) => (
          <text key={f} x={0} y={i * laneH + laneH / 2 + 4} className="tl-lane" data-dim={family !== "all" && family !== f}>
            {FAMILY_LABEL[f]}
          </text>
        ))}
        {storms.map((s) => {
          const li = lanes.indexOf(s.family);
          if (li < 0) return null;
          const dim = family !== "all" && family !== s.family;
          return (
            <circle
              key={s.id}
              cx={x(s.start)}
              cy={li * laneH + laneH / 2}
              r={r(s.out)}
              className="tl-dot"
              data-dim={dim ? "true" : undefined}
              data-hover={hover === s.id ? "true" : undefined}
              onPointerEnter={(e) => {
                onIntent(s.id);
                showTip(
                  {
                    title: `${s.type}, ${date(s.start)}`,
                    rows: [
                      ["Customers out", int(s.out)],
                      ["Counties", String(s.n)],
                    ],
                    note: "Click to replay",
                  },
                  e.clientX,
                  e.clientY,
                );
              }}
              onPointerMove={(e) => moveTip(e.clientX, e.clientY)}
              onPointerLeave={() => {
                onIntent(null);
                hideTip();
              }}
              onClick={() => {
                hideTip();
                go({ storm: s.id });
              }}
            />
          );
        })}
      </svg>
    </div>
  );
}
