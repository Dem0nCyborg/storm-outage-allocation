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

let askStatus: Promise<{ enabled: boolean; model?: string }> | null = null;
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

  // place beside the anchor: left of it when it sits on the right half, above it when low;
  // re-placed whenever the panel's height changes (the follow-up box, an answer arriving)
  const [h, setH] = useState(0);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([en]) => setH(en.borderBoxSize?.[0]?.blockSize ?? en.target.clientHeight));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, [ex, !!e]);
  useLayoutEffect(() => {
    if (!ex || !ref.current) return;
    const a = ex.anchor;
    const h = Math.min(ref.current.offsetHeight, innerHeight - 80);
    const gap = 12;
    let x = a.x + a.w / 2 > innerWidth / 2 ? a.x - W - gap : a.x + a.w + gap;
    let y = a.y;
    if (a.y > innerHeight * 0.55) {
      x = Math.min(Math.max(a.x, 12), innerWidth - W - 12);
      y = a.y - h - gap;
    }
    x = Math.min(Math.max(x, 12), innerWidth - W - 12);
    y = Math.min(Math.max(y, 64), innerHeight - h - 12);
    setPos({ x, y });
  }, [ex, e, h]);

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
      style={{ transform: `translate3d(${pos.x}px, ${pos.y}px, 0)`, width: W }}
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

function Ask({ explanation, stormId }: { explanation: Explanation; stormId: string }) {
  const [status, setStatus] = useState<{ enabled: boolean; model?: string } | null>(null);
  const [q, setQ] = useState("");
  const [state, setState] = useState<{ busy: boolean; answer?: string; error?: string; asked?: string; model?: string }>({
    busy: false,
  });
  useEffect(() => void getAskStatus().then(setStatus), []);
  if (!status?.enabled) return null;

  const ask = async (question: string) => {
    const text = question.trim();
    if (!text || state.busy) return;
    setState({ busy: true, asked: text });
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          storm: stormId,
          context: { title: explanation.title, kind: explanation.kicker, paragraphs: explanation.paragraphs, facts: explanation.facts },
        }),
      });
      const j = await r.json();
      setState(
        r.ok
          ? { busy: false, answer: j.answer, asked: text, model: j.model }
          : { busy: false, error: j.error ?? "No answer.", asked: text },
      );
    } catch {
      setState({ busy: false, error: "The answer service is not reachable.", asked: text });
    }
    setQ("");
  };

  return (
    <div className="ask">
      <div className="ask-head">
        <span>Ask a follow-up</span>
        <span className="ask-badge" title="Answers come from a language model given only the numbers above">
          AI · {status.model}
        </span>
      </div>
      {!state.answer && !state.busy && (
        <div className="ask-chips">
          {explanation.suggestions.map((s) => (
            <button key={s} className="chip" onClick={() => ask(s)}>
              {s}
            </button>
          ))}
        </div>
      )}
      {state.asked && (state.busy || state.answer || state.error) && <p className="ask-q">{state.asked}</p>}
      {state.busy && (
        <div className="ask-loading" aria-busy="true">
          <span className="sk" />
          <span className="sk" />
        </div>
      )}
      {state.answer && (
        <div className="ask-a" aria-live="polite">
          {state.answer.split(/\n{2,}/).map((p, i) => (
            <p key={i}>{p}</p>
          ))}
          <span className="ask-note">
            AI-written by {state.model ?? status.model} from the numbers above; every number in it was checked against them.
          </span>
        </div>
      )}
      {state.error && <p className="ask-err">{state.error}</p>}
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
          placeholder="Ask about this, in your own words…"
          maxLength={300}
          aria-label="Your question"
          disabled={state.busy}
        />
        <button className="btn" type="submit" disabled={state.busy || !q.trim()}>
          Ask
        </button>
      </form>
    </div>
  );
}
