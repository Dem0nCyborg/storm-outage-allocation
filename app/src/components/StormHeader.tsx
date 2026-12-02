import type { Manifest } from "../lib/data";
import type { StormModel } from "../lib/playback";
import { OUT_LABELS } from "../lib/playback";
import { count, dateRange, int, short } from "../lib/format";
import { useUI } from "../lib/store";
import { Segmented } from "./Segmented";
import { openExplain, Term } from "./Explain";

export function StormHeader({ model, manifest }: { model: StormModel; manifest: Manifest }) {
  const f = model.file;
  const ti = (t: number) => f.taus.indexOf(t);
  const lo = f.total.q[ti(0.05)];
  const hi = f.total.q[ti(0.95)];
  const med = f.total.q[ti(0.5)];
  const states = [...new Set(f.counties.fips.map((x) => (x.startsWith("34") ? "NJ" : x.startsWith("36") ? "NY" : "PA")))];
  return (
    <div className="storm-head">
      <div className="sh-title">
        <h2>{f.type}</h2>
        <span className="sh-dates">{dateRange(f.series.first_event, f.series.last_event)}</span>
      </div>
      <div className="sh-meta">
        <span className="tag" data-test={f.year === 2024 ? "true" : undefined}>
          {f.year === 2024 ? <Term id="test_year">{`${f.year} · ${manifest.years[String(f.year)]}`}</Term> : `${f.year} · ${manifest.years[String(f.year)]}`}
        </span>
        <span className="tag">{states.join(" · ")}</span>
        <span className="tag">{count(f.counties.fips.length, "county", "counties")}</span>
        <span className="tag">{count(f.noaa.n_events, "NOAA report")}</span>
      </div>
      <dl
        className="sh-stats"
        data-explainable="true"
        role="button"
        tabIndex={0}
        aria-label="Storm totals: explain"
        onClick={(e) => openExplain({ kind: "total" }, e.currentTarget)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openExplain({ kind: "total" }, e.currentTarget);
          }
        }}
      >
        <div>
          <dt>
            <i className="key dot" style={{ background: "var(--ink)" }} />
            Actual
          </dt>
          <dd className="num">{int(f.total.actual_out)}</dd>
        </div>
        <div>
          <dt>
            <i className="key" style={{ background: "var(--ours)" }} />
            Our median
          </dt>
          <dd className="num">
            {int(med)}
          </dd>
        </div>
        <div>
          <dt>Our 90% range</dt>
          <dd className="num">
            {short(lo)} – {short(hi)}
          </dd>
        </div>
        <div>
          <dt>
            <i className="key diamond" style={{ background: "var(--lgbm)" }} />
            LightGBM
          </dt>
          <dd className="num">
            {int(f.total.lgbm)}
          </dd>
        </div>
        <p className="sh-note muted">
          <Term id="sum_of_peaks">Customers out at peak, summed over counties</Term> · click for an explanation
        </p>
      </dl>
    </div>
  );
}

export function OutLegend() {
  const view3d = useUI((s) => s.view3d);
  const set = useUI((s) => s.set);
  return (
    <div className="out-legend" aria-label="Map legend">
      <div className="ol-head">
        <span className="ol-title">
          Customers without power, share of county (observed)
          {view3d && <span className="muted"> · height: square-root scale</span>}
        </span>
        <span className="ol-toggle" title="Toggle the 3D view · V">
          <Segmented
            label="Map view"
            size="sm"
            value={view3d ? "3d" : "2d"}
            onChange={(v) => set({ view3d: v === "3d" })}
            options={[
              { v: "2d", label: "2D" },
              { v: "3d", label: "3D" },
            ]}
          />
        </span>
      </div>
      <span className="ol-ramp">
        {OUT_LABELS.map((l, i) => (
          <span key={l} className="ol-step">
            <i style={{ background: `var(--out-${i})` }} />
            <small className="num">{l}</small>
          </span>
        ))}
        <span className="ol-step">
          <i className="ol-nodata" />
          <small>no data</small>
        </span>
      </span>
    </div>
  );
}
