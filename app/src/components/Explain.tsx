import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { Manifest } from "../lib/data";
import type { Geo } from "../lib/geo";
import type { Clock, StormModel } from "../lib/playback";
import { explainCounty, explainPlan, explainTotal, type ExplainTarget, type Explanation } from "../lib/explain";
import { GLOSSARY } from "../lib/glossary";
import { useUI } from "../lib/store";
import { Close } from "./Icons";

// The explanation panel: opens beside whatever was clicked (a county row, a plan, a total, a
// term), never over it, and follows the playback while open. Esc or the close button returns
// focus to where it came from. A follow-up box appears only when the local language-model proxy
// is running (`make app` with GEMINI_API_KEY in .env).

export interface Anchor {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function openExplain(target: ExplainTarget, el: Element | null) {
  const r = el?.getBoundingClientRect();
  const anchor = r ? { x: r.left, y: r.top, w: r.width, h: r.height } : { x: innerWidth / 2, y: innerHeight / 3, w: 0, h: 0 };
  useUI.getState().set({ explain: { target, anchor, from: el instanceof HTMLElement ? el : null } });
}

/** A term with a dotted underline that opens its definition. */
export function Term({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <button
      type="button"
      className="term"
      onClick={(e) => {
        e.stopPropagation();
        openExplain({ kind: "term", id }, e.currentTarget);
      }}
      aria-label={`${GLOSSARY[id]?.term ?? id}: what this means`}
    >
      {children}
    </button>
  );
}

let askStatus: Promise<{ enabled: boolean; model?: string; models?: string[] }> | null = null;
const getAskStatus = () =>
  (askStatus ??= fetch("/api/ask/status")
    .then((r) => (r.ok ? r.json() : { enabled: false }))
    .catch(() => ({ enabled: false })));

const W = 380;

export function ExplainPanel({ model, clock, geo, manifest }: { model: StormModel | null; clock: Clock | null; geo: Geo; manifest: Manifest }) {
  const ex = useUI((s) => s.explain);
  const share = useUI((s) => s.share);
  const set = useUI((s) => s.set);
  const [e, setE] = useState<Explanation | null>(null);
  const ref = useRef<HTMLElement>(null);
  const [pos, setPos] = useState({ x: 0, y: 0 });

  // build (and keep rebuilding while the storm plays)
  useEffect(() => {
    if (!ex) return setE(null);
    const build = (t: number): Explanation | null => {
      const tg = ex.target;
      if (tg.kind === "term") {
        const g = GLOSSARY[tg.id];
        return g ? { title: g.term, kicker: "What this means", paragraphs: g.body, facts: [], terms: [], suggestions: [] } : null;
      }
      if (!model) return null;
      if (tg.kind === "county") return explainCounty(model, tg.fips, t, share, geo);
      if (tg.kind === "plan") return explainPlan(model, tg.key, t, share, geo, manifest);
      return explainTotal(model);
    };
    if (!clock || ex.target.kind === "term") return setE(build(0));
    let last = -1;
    return clock.on((t) => {
      const k = Math.floor(t / 4); // refresh once per storm-hour
      if (k !== last) {
        last = k;
        setE(build(t));
      }
    });
  }, [ex, model, clock, share, geo, manifest]);

  // Docked in one place, whatever was clicked: the top of the map area, just left of the forecast
  // panel (or of the story/US panels). Height is bounded by the window and the panel scrolls, so
  // it can never run off screen; on phones it is a bottom sheet (CSS).
  useLayoutEffect(() => {
    if (!ex) return;
    const panel = document.querySelector<HTMLElement>(".layer.right .panel");
    const right = panel ? panel.getBoundingClientRect().left - 12 : innerWidth - 12;
    setPos({ x: Math.max(12, right - W), y: 64 });
  }, [ex]);

  useEffect(() => {
    if (!ex) return;
    ref.current?.focus({ preventScroll: true });
    const onKey = (k: KeyboardEvent) => {
      if (k.key === "Escape") {
        k.stopImmediatePropagation();
        close();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ex]);

  const close = () => {
    const from = useUI.getState().explain?.from;
    set({ explain: null });
    from?.focus({ preventScroll: true });
  };

  if (!ex || !e) return null;
  return (
    <aside
      ref={ref}
      className="explain"
      role="dialog"
      aria-modal="false"
      aria-labelledby="ex-title"
      tabIndex={-1}
      style={{ ["--ex-x" as string]: `${pos.x}px`, ["--ex-y" as string]: `${pos.y}px`, ["--ex-w" as string]: `${W}px` }}
      onWheel={(ev) => ev.stopPropagation()}
      key={JSON.stringify(ex.target)}
    >
      <header>
        <div>
          <span className="ex-kicker">{e.kicker}</span>
          <h3 id="ex-title">{e.title}</h3>
        </div>
        <button className="icon-btn" onClick={close} aria-label="Close explanation (Esc)">
          <Close size={16} />
        </button>
      </header>
      <div className="ex-body">
        {e.paragraphs.map((p, i) => (
          <p key={i}>{p}</p>
        ))}
        {e.terms.length > 0 && (
          <div className="ex-terms">
            {e.terms.map((t) => (
              <Term key={t} id={t}>
                {GLOSSARY[t]?.term}
              </Term>
            ))}
          </div>
        )}
        {ex.target.kind !== "term" && <Ask explanation={e} stormId={model?.file.id ?? ""} />}
      </div>
    </aside>
  );
}

interface Turn {
  q: string;
  a?: string;
  error?: string;
  model?: string;
}

function Ask({ explanation, stormId }: { explanation: Explanation; stormId: string }) {
  const [status, setStatus] = useState<{ enabled: boolean; model?: string; models?: string[] } | null>(null);
  const [q, setQ] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => void getAskStatus().then(setStatus), []);
  // Braces matter: newer Chrome returns a Promise from scrollIntoView, and an effect must return
  // nothing or a cleanup function (a returned Promise is later called and crashes the page).
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" });
  }, [turns.length, busy]);
  if (!status?.enabled) return null;

  const ask = async (question: string) => {
    const text = question.trim();
    if (!text || busy) return;
    const history = turns.filter((t) => t.a).map((t) => ({ q: t.q, a: t.a! }));
    setTurns((ts) => [...ts, { q: text }]);
    setBusy(true);
    setQ("");
    let turn: Turn;
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          history,
          storm: stormId,
          context: { title: explanation.title, kind: explanation.kicker, paragraphs: explanation.paragraphs, facts: explanation.facts },
        }),
      });
      const j = await r.json();
      turn = r.ok ? { q: text, a: j.answer, model: j.model } : { q: text, error: j.error ?? "No answer." };
    } catch {
      turn = { q: text, error: "The answer service is not reachable." };
    }
    setTurns((ts) => [...ts.slice(0, -1), turn]);
    setBusy(false);
  };

  return (
    <div className="ask">
      <div className="ask-head">
        <span>Ask a follow-up</span>
        <span
          className="ask-badge"
          title={`Answers come from Gemini (${(status.models ?? [status.model]).join(", ")}, in that order), given only the numbers above`}
        >
          AI · Gemini
        </span>
      </div>
      {turns.length === 0 && (
        <div className="ask-chips">
          {explanation.suggestions.map((s) => (
            <button key={s} className="chip" onClick={() => ask(s)}>
              {s}
            </button>
          ))}
        </div>
      )}
      {turns.map((t, i) => (
        <div key={i} className="ask-turn">
          <p className="ask-q">{t.q}</p>
          {t.a && (
            <div className="ask-a" aria-live="polite">
              {t.a.split(/\n{2,}/).map((p, k) => (
                <p key={k}>{p}</p>
              ))}
              <span className="ask-note">AI-written by {t.model}; every number in it was checked against the numbers above.</span>
            </div>
          )}
          {t.error && <p className="ask-err">{t.error}</p>}
          {!t.a && !t.error && busy && (
            <div className="ask-loading" aria-busy="true">
              <span className="sk" />
              <span className="sk" />
            </div>
          )}
        </div>
      ))}
      <div ref={endRef} />
      <form
        className="ask-form"
        onSubmit={(ev) => {
          ev.preventDefault();
          void ask(q);
        }}
      >
        <input
          value={q}
          onChange={(ev) => setQ(ev.target.value)}
          placeholder={turns.length ? "Ask another question…" : "Ask about this, in your own words…"}
          maxLength={300}
          aria-label="Your question"
          disabled={busy}
        />
        <button className="btn" type="submit" disabled={busy || !q.trim()}>
          Ask
        </button>
      </form>
    </div>
  );
}
