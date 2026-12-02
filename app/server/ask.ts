import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";
import { unsupportedNumbers } from "./numbers.ts";

// Local "Ask a follow-up" proxy for the demo, served by Vite (`make app`, `make app-dev`) at
// /api/ask. The Gemini key is read on the server side from the repository's .env and never sent
// to the browser. The model is given only the explanation the user is looking at (text + facts)
// and a fixed background, and every number in its answer is checked against them; an answer
// with any other number is retried once and then refused. Off when GEMINI_API_KEY is unset.
// GEMINI_MODEL may list several models, comma-separated: when one is busy (503/429), times out or
// does not exist, the next is tried, so a demo survives a demand spike on one model. A model that
// was busy or timed out is skipped for COOLDOWN_MS, so only the first question after a spike waits.

const BACKGROUND = `Project background (for definitions only):
- Counties in New Jersey, New York and Pennsylvania; outages from the US Department of Energy's EAGLE-I feed every 15 minutes; storms from NOAA reports.
- Our forecast gives each county a range for its peak share of customers out (median, 25-75%, 5-95%). LightGBM gives one number per county, not a range: comparing "ranges" means asking whether the actual peak landed inside our range, and how far our median and LightGBM's number were from it.
- A copula links counties so they can be hit together; it gives a range for the whole storm.
- Every crew plan uses the same optimizer; only the forecast differs. The share-of-customers plan uses no forecast.
- The hindsight plan places the same crews knowing the actual outage; "+X% vs hindsight" means X% more customer-hours lost than that ideal.
- Plans that hold crews back send them once the peaks are known; a late crew counts as half a crew placed in advance (an assumption).
- Customer-hours and restoration times are modelled with an assumed crew effect, not observed. The outage on the map is observed.
- 2024 is the held-out test year.`;

const SYSTEM = `You explain a storm-outage forecasting demo to a general audience during a class presentation.
"This", "here" and "it" mean the item described under FACTS (a county, a crew plan or a storm total), never your own answer. Earlier questions and answers in this conversation are about the same item; use them as context.
How to answer: answer the question itself in the first sentence. Begin with "Yes", "Partly" or "No" only when the question can be answered yes or no. For "which is better", name the one you would choose and why; for "why" or "what", explain directly. Then give the one to three facts that support it, in plain language. Do not repeat facts that do not bear on the question and do not add disclaimers. At most 90 words, one or two short paragraphs, no headings, lists or markdown.
You may compare and judge (closer, further off, over-forecast, under-forecast, wasted, well placed): the lines starting "Accuracy:", "Crews:", "Placement:" and "Verdict:" under FACTS are computed from the data, so rely on them.
Numbers: use only numbers that appear under FACTS or BACKGROUND, written as they appear there; never calculate new numbers, percentages, counts or dates.
Customer-hours and restoration times are modelled; say so only if the question is about them. Do not state causes (weather, equipment) as facts.`;

const MAX_TURNS = 4; // earlier question/answer pairs sent with a follow-up

interface Body {
  question: string;
  history?: { q: string; a: string }[];
  storm: string;
  context: { title: string; kind: string; paragraphs: string[]; facts: [string, string][] };
}

export function askPlugin(env: Record<string, string | undefined>): Plugin {
  const key = env.GEMINI_API_KEY?.trim();
  const models = (env.GEMINI_MODEL?.trim() || "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-flash-lite-latest")
    .split(",")
    .map((m) => m.trim())
    .filter(Boolean);
  const model = models[0];
  const base = env.GEMINI_BASE_URL?.trim() || "https://generativelanguage.googleapis.com";
  const cache = new Map<string, string>();
  const cacheModel = new Map<string, string>();
  const recent: number[] = [];

  class ModelError extends Error {
    constructor(
      public code: number,
      msg: string,
    ) {
      super(msg);
    }
  }
  const SKIP = new Set([404, 408, 429, 500, 502, 503, 504]); // try the next model
  const COOLDOWN_MS = 90_000; // busy or slow
  const QUOTA_MS = 60 * 60_000; // daily quota used up: skip for an hour
  const busyUntil = new Map<string, number>();

  /** Ask each model in turn until one answers; returns the answer and the model that gave it.
   *  Models in cool-down are tried last, only if every other model failed too. */
  const callAny = async (contents: Turn[]): Promise<{ text: string; model: string }> => {
    const now = Date.now();
    const order = [...models.filter((m) => (busyUntil.get(m) ?? 0) <= now), ...models.filter((m) => (busyUntil.get(m) ?? 0) > now)];
    let last: unknown = null;
    for (const m of order) {
      const t0 = Date.now();
      try {
        const text = await callModel(m, contents, 0);
        busyUntil.delete(m);
        console.log(`[ask] answered by ${m} in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
        return { text, model: m };
      } catch (e) {
        last = e;
        const code = e instanceof ModelError ? e.code : e instanceof Error && e.name === "AbortError" ? 408 : 0;
        const msg = e instanceof Error ? e.message : String(e);
        const quota = code === 429 && /quota/i.test(msg);
        if (quota) busyUntil.set(m, Date.now() + QUOTA_MS);
        else if ([408, 429, 503].includes(code)) busyUntil.set(m, Date.now() + COOLDOWN_MS);
        const why = code === 408 ? "timed out" : quota ? "429 quota used up" : `${code || ""} ${msg.split("\n")[0]}`.trim();
        console.warn(`[ask] ${m}: ${why}${quota ? " (skipped for 1 h)" : busyUntil.has(m) ? " (skipped for 90 s)" : ""}`);
        if (!SKIP.has(code)) break;
      }
    }
    throw last;
  };

  // Short explanations need little or no thinking; thinking tokens count against the output budget
  // (with "low", a Lite model spent 766 of 800 tokens thinking and stopped mid-sentence). Try
  // "minimal" first, step up when a model rejects a level, and never accept a truncated answer.
  const LEVELS: (string | null)[] = ["minimal", "low", null];
  const lastSentence = (t: string) => {
    const i = Math.max(t.lastIndexOf(". "), t.lastIndexOf(".\n"), t.endsWith(".") ? t.length - 1 : -1);
    return i > 40 ? t.slice(0, i + 1) : "";
  };

  type Turn = { role: "user" | "model"; parts: { text: string }[] };
  const callModel = async (m: string, contents: Turn[], li: number): Promise<string> => {
    const level = LEVELS[li];
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 10_000);
    try {
      const r = await fetch(`${base}/v1beta/models/${encodeURIComponent(m)}:generateContent`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": key! },
        signal: ctrl.signal,
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: SYSTEM }] },
          contents,
          generationConfig: {
            temperature: 0.3,
            maxOutputTokens: 2048,
            ...(level ? { thinkingConfig: { thinkingLevel: level } } : {}),
          },
        }),
      });
      const j = (await r.json().catch(() => ({}))) as {
        candidates?: { finishReason?: string; content?: { parts?: { text?: string; thought?: boolean }[] } }[];
        error?: { message?: string };
      };
      if (!r.ok) {
        // a thinking level this model does not take: try the next one
        if (r.status === 400 && li < LEVELS.length - 1 && /thinking/i.test(j.error?.message ?? ""))
          return callModel(m, contents, li + 1);
        throw new ModelError(r.status, j.error?.message ?? `request failed (${r.status})`);
      }
      const c = j.candidates?.[0];
      const text = (c?.content?.parts ?? [])
        .filter((p) => !p.thought)
        .map((p) => p.text ?? "")
        .join("")
        .trim();
      if (c?.finishReason === "MAX_TOKENS") {
        console.warn(`[ask] ${m}: answer cut off at the token limit${level ? ` (thinking ${level})` : ""}`);
        if (level && li < LEVELS.length - 1) return callModel(m, contents, LEVELS.length - 1);
        return lastSentence(text);
      }
      return text;
    } finally {
      clearTimeout(timer);
    }
  };

  const handler = async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const url = req.url ?? "";
    if (!url.startsWith("/api/ask")) return next();
    const send = (code: number, obj: unknown) => {
      res.statusCode = code;
      res.setHeader("Content-Type", "application/json");
      res.setHeader("Cache-Control", "no-store");
      res.end(JSON.stringify(obj));
    };
    if (url.startsWith("/api/ask/status")) return send(200, { enabled: !!key, model: key ? model : undefined, models });
    if (req.method !== "POST") return send(405, { error: "POST only" });
    if (!key) return send(503, { error: "Follow-up questions are off: no GEMINI_API_KEY in .env." });

    let raw = "";
    for await (const chunk of req) {
      raw += chunk;
      if (raw.length > 32_000) return send(413, { error: "Request too large." });
    }
    let body: Body;
    try {
      body = JSON.parse(raw);
    } catch {
      return send(400, { error: "Bad request." });
    }
    const question = String(body.question ?? "").trim().slice(0, 300);
    const ctx = body.context;
    if (!question || !ctx?.title || !Array.isArray(ctx.paragraphs) || !Array.isArray(ctx.facts))
      return send(400, { error: "Bad request." });

    const now = Date.now();
    while (recent.length && now - recent[0] > 60_000) recent.shift();
    if (recent.length >= 20) return send(429, { error: "Too many questions in a minute; try again shortly." });

    const facts = [
      `${ctx.kind}: ${ctx.title} (storm ${body.storm})`,
      ...ctx.paragraphs.map(String),
      ...ctx.facts.map(([k, v]) => `${k}: ${v}`),
    ].join("\n");
    const history = (Array.isArray(body.history) ? body.history : [])
      .slice(-MAX_TURNS)
      .map((h) => ({ q: String(h.q ?? "").slice(0, 300), a: String(h.a ?? "").slice(0, 1500) }))
      .filter((h) => h.q && h.a);
    const cacheKey = JSON.stringify([question, facts, history]);
    const hit = cache.get(cacheKey);
    if (hit) return send(200, { answer: hit, model: cacheModel.get(cacheKey) ?? model, cached: true });
    recent.push(now);

    // the facts go with the first question; earlier answers (already checked) stay in the thread
    const head = `FACTS\n${facts}\n\nBACKGROUND\n${BACKGROUND}\n\nQUESTION\n`;
    const qs = [...history.map((h) => h.q), question];
    const contents = (last: string): Turn[] => [
      ...history.flatMap((h, i): Turn[] => [
        { role: "user", parts: [{ text: i === 0 ? head + h.q : h.q }] },
        { role: "model", parts: [{ text: h.a }] },
      ]),
      { role: "user", parts: [{ text: history.length ? last : head + last }] },
    ];
    const allowedText = `${facts}\n${BACKGROUND}\n${qs.join("\n")}\n${history.map((h) => h.a).join("\n")}`;
    try {
      let { text: answer, model: used } = await callAny(contents(question));
      let bad = unsupportedNumbers(answer, allowedText);
      if (bad.length) {
        console.warn(`[ask] ${used}: answer used numbers not in the facts (${bad.join(", ")}); asking again`);
        ({ text: answer, model: used } = await callAny(
          contents(
            `${question}\n\n(Your previous answer used numbers that are not in FACTS or BACKGROUND: ${bad.join(", ")}. Answer again using only numbers given above, or no numbers.)`,
          ),
        ));
        bad = unsupportedNumbers(answer, allowedText);
      }
      // small models append the "modelled" reminder to every answer; keep it only when it is asked about
      if (!/customer.?hours|restor|hours|modell?ed/i.test(question))
        answer = answer.replace(/\s*Customer-hours and restoration times are modell?ed[^.]*\.\s*/gi, " ").trim();
      if (!answer) return send(502, { error: "The model gave no answer; try rephrasing." });
      if (bad.length) return send(422, { error: "Couldn't answer using only the numbers shown here. Try rephrasing the question." });
      if (cache.size > 200) cache.delete(cache.keys().next().value as string);
      cache.set(cacheKey, answer);
      cacheModel.set(cacheKey, used);
      return send(200, { answer, model: used });
    } catch (e) {
      const code = e instanceof ModelError ? e.code : 0;
      const msg =
        e instanceof Error && e.name === "AbortError"
          ? "Gemini took too long to answer; try again."
          : code === 503 || code === 429
            ? "Gemini is busy right now (high demand on every model tried). Try again in a moment."
            : code === 400 || code === 401 || code === 403
              ? "Gemini refused the request: check GEMINI_API_KEY in .env and restart make app."
              : "Gemini could not be reached; check the network.";
      console.warn(`[ask] gave up: ${msg}`);
      return send(502, { error: msg });
    }
  };

  return {
    name: "ask-proxy",
    configureServer(server) {
      server.middlewares.use((req, res, next) => void handler(req, res, next));
    },
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => void handler(req, res, next));
    },
  };
}
