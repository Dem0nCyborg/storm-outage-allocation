import { AnimatePresence, motion, MotionConfig } from "motion/react";
import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { CommandMenu } from "./components/CommandMenu";
import { Dock } from "./components/Dock";
import { ForecastPanel } from "./components/ForecastPanel";
import { MapStage } from "./components/MapStage";
import { StormHeader, OutLegend } from "./components/StormHeader";
import { StormPicker } from "./components/StormPicker";
import { TooltipLayer } from "./components/Tooltip";
import { ExplainPanel } from "./components/Explain";
import { TopBar } from "./components/TopBar";
import { UsIntro } from "./components/UsIntro";
import { loadBoot, loadStorm, type Boot } from "./lib/data";
import { buildGeo } from "./lib/geo";
import { computeLayout } from "./lib/layout";
import { buildModel, Clock, type StormModel } from "./lib/playback";
import { reducedMotion, up, useUI } from "./lib/store";

const Map3D = lazy(() => import("./components/Map3D"));
const Story = lazy(() => import("./components/Story"));

const panelIn = {
  initial: { opacity: 0, x: 24, filter: "blur(2px)" },
  animate: { opacity: 1, x: 0, filter: "blur(0px)" },
  exit: { opacity: 0, x: 16, filter: "blur(2px)", transition: { duration: 0.18 } },
};
const dockIn = {
  initial: { opacity: 0, y: 24 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: 16, transition: { duration: 0.18 } },
};

export function App() {
  const [boot, setBoot] = useState<Boot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [size, setSize] = useState({ W: window.innerWidth, H: window.innerHeight });
  const route = useUI((s) => s.route);
  const view3d = useUI((s) => s.view3d);
  const explainMode = useUI((s) => s.explainMode);
  const [model, setModel] = useState<StormModel | null>(null);
  const [stormError, setStormError] = useState<string | null>(null);

  useEffect(() => {
    loadBoot().then(setBoot, (e: Error) => setError(e.message));
    let raf = 0;
    const onResize = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => setSize({ W: window.innerWidth, H: window.innerHeight }));
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const geo = useMemo(() => (boot ? buildGeo(boot) : null), [boot]);
  const layout = useMemo(() => computeLayout(size.W, size.H), [size]);

  // Load the storm file for the route; keep the previous model until the next one is ready.
  useEffect(() => {
    if (!route.storm || !boot) {
      setModel(null);
      return;
    }
    let live = true;
    setStormError(null);
    loadStorm(route.storm).then(
      (f) => live && setModel(buildModel(f, Object.keys(f.plans))),
      (e: Error) => live && setStormError(e.message),
    );
    return () => void (live = false);
  }, [route.storm, boot]);

  const clock = useMemo(() => (model ? new Clock(model.horizon) : null), [model]);
  useEffect(() => {
    if (!clock) return;
    clock.start();
    const auto = reducedMotion() ? 0 : window.setTimeout(() => clock.play(), 1100);
    return () => {
      window.clearTimeout(auto);
      clock.stop();
    };
  }, [clock]);

  // Keyboard: Esc goes up a level; in a storm, Space plays, arrows step an hour (Shift: 6 h),
  // 1-5 pick the crew budget. Shortcut actions are never animated.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const st = useUI.getState();
      if (st.menuOpen || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target instanceof Element ? e.target : null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (e.key === "?") return st.set({ explainMode: !st.explainMode });
      if (e.key === "Escape") return st.explainMode ? st.set({ explainMode: false }) : up();
      if (!clock || !boot) return;
      const onButton = tag === "BUTTON" || target?.getAttribute("role") === "radio";
      if (e.key === " " && !onButton) {
        e.preventDefault();
        clock.toggle();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        if (target?.closest(".seg, .storm-list")) return;
        e.preventDefault();
        clock.pause();
        clock.seek(clock.t + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 24 : 4));
      } else if (e.key === "v" || e.key === "V") st.set({ view3d: !st.view3d });
      else if (e.key === "Home") clock.seek(0);
      else if (e.key === "End") clock.seek(clock.horizon);
      else if (/^[1-5]$/.test(e.key)) {
        const s = boot.manifest.budget_shares[Number(e.key) - 1];
        if (s !== undefined) st.set({ share: s });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [clock, boot]);

  if (error)
    return (
      <div className="fatal">
        <h1>The demo data is missing</h1>
        <p>{error}</p>
        <p className="muted">
          Run <code>make demo-data</code> in the repository, then <code>make app</code>.
        </p>
      </div>
    );

  const view = route.storm ? "storm" : route.state ? "state" : "us";
  const stormRow = boot?.storms.find((s) => s.id === route.storm) ?? null;
  const countiesIn = route.state && geo ? geo.counties.filter((c) => c.p.state === route.state).length : 0;
  const ready = model && clock && model.file.id === route.storm;

  return (
    <MotionConfig reducedMotion="user" transition={{ duration: 0.32, ease: [0.32, 0.72, 0, 1] }}>
      <div
        className="app"
        data-view={view}
        data-compact={layout.compact ? "true" : undefined}
        data-3d={view === "storm" && view3d && ready ? "true" : undefined}
        data-explain={explainMode ? "true" : undefined}
        style={{
          ["--panel-w" as string]: `${layout.panelW}px`,
          ["--dock-h" as string]: `${layout.dockH}px`,
          ["--gap" as string]: `${layout.gap}px`,
        }}
      >
        <TopBar storm={stormRow} />
        {geo && boot ? (
          <MapStage geo={geo} storms={boot.storms} layout={layout} model={ready ? model : null} clock={ready ? clock : null} />
        ) : (
          <div className="map-skeleton" aria-hidden="true" />
        )}

        {view === "storm" && view3d && ready && geo && (
          <Suspense fallback={<div className="map3d-loading">Loading 3D view…</div>}>
            <Map3D model={model!} clock={clock!} geo={geo} rect={layout.stage3d} focus={layout.safe.storm} />
          </Suspense>
        )}

        <AnimatePresence mode="popLayout">
          {boot && view === "us" && (
            <motion.div key="us" className="layer" {...dockIn}>
              <UsIntro storms={boot.storms} manifest={boot.manifest} />
            </motion.div>
          )}
          {boot && view === "state" && (
            <motion.div key={`state-${route.state}`} className="layer right" {...panelIn}>
              <StormPicker storms={boot.storms} counties={countiesIn} />
            </motion.div>
          )}
          {boot && geo && view === "storm" && (
            <motion.div key="storm-right" className="layer right" {...panelIn}>
              {ready ? (
                <ForecastPanel model={model!} clock={clock!} geo={geo} />
              ) : (
                <PanelSkeleton error={stormError} />
              )}
            </motion.div>
          )}
          {boot && geo && view === "storm" && (
            <motion.div key="storm-dock" className="layer bottom" {...dockIn}>
              {ready ? <Dock model={model!} clock={clock!} manifest={boot.manifest} geo={geo} /> : <DockSkeleton />}
            </motion.div>
          )}
          {boot && view === "storm" && ready && (
            <motion.div key={`head-${model!.file.id}`} className="layer head" initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
              <StormHeader model={model!} manifest={boot.manifest} />
              <OutLegend />
            </motion.div>
          )}
        </AnimatePresence>

        {boot && geo && route.how && (
          <Suspense fallback={<div className="story story-loading" />}>
            <Story boot={boot} geo={geo} />
          </Suspense>
        )}

        {boot && geo && (
          <ExplainPanel model={ready ? model : null} clock={ready ? clock : null} geo={geo} manifest={boot.manifest} />
        )}
        {boot && <CommandMenu storms={boot.storms} />}
        <TooltipLayer />
      </div>
    </MotionConfig>
  );
}

function PanelSkeleton({ error }: { error: string | null }) {
  return (
    <aside className="panel skeleton" aria-busy={!error}>
      {error ? (
        <div className="empty">
          <p>{error}</p>
        </div>
      ) : (
        <>
          <span className="sk sk-title" />
          <span className="sk sk-line" />
          {Array.from({ length: 9 }, (_, i) => (
            <span key={i} className="sk sk-row" />
          ))}
        </>
      )}
    </aside>
  );
}

function DockSkeleton() {
  return (
    <section className="dock skeleton" aria-busy="true">
      <span className="sk sk-transport" />
      <div className="sk-cards">
        {Array.from({ length: 6 }, (_, i) => (
          <span key={i} className="sk sk-card" />
        ))}
      </div>
    </section>
  );
}
