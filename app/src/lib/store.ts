import { create } from "zustand";
import type { ExplainTarget } from "./explain";

// Navigation lives in the URL hash (#/PA/20240809_01) so links work and the browser's back button
// reverses a zoom. Everything else is UI state.

export interface Route {
  state: string | null; // NJ | NY | PA
  storm: string | null;
  how: boolean; // the "How it works" page
}

export function parseHash(h = location.hash): Route {
  const [, st, storm] = h.replace(/^#/, "").split("/");
  if (st === "how") return { state: null, storm: null, how: true };
  const state = st && ["NJ", "NY", "PA"].includes(st.toUpperCase()) ? st.toUpperCase() : null;
  return { state, storm: state && storm ? storm : null, how: false };
}

export function go(r: Partial<Route>) {
  const next = { ...parseHash(), how: false, ...r };
  const h = next.how ? "#/how" : next.state ? `#/${next.state}${next.storm ? `/${next.storm}` : ""}` : "#/";
  if (h !== location.hash) location.hash = h;
}

export function up() {
  const r = parseHash();
  if (r.how) go({ how: false, state: null, storm: null });
  else if (r.storm) go({ storm: null });
  else if (r.state) go({ state: null, storm: null });
}

export type Theme = "dark" | "light";
export type SortKey = "date" | "size";

interface UI {
  route: Route;
  year: number;
  family: string; // "all" | family
  sort: SortKey;
  share: number; // crew budget share
  hoverStorm: string | null;
  hoverState: string | null;
  focus: string | null; // county fips highlighted across map and panels
  view3d: boolean;
  explain: { target: ExplainTarget; anchor: { x: number; y: number; w: number; h: number }; from: HTMLElement | null } | null;
  explainMode: boolean; // `?`: outline everything that can be explained
  menuOpen: boolean;
  theme: Theme;
  set: (p: Partial<Omit<UI, "set">>) => void;
}

function initialTheme(): Theme {
  const t = document.documentElement.dataset.theme;
  return t === "light" ? "light" : "dark";
}

export const useUI = create<UI>((set) => ({
  route: parseHash(),
  year: 2024,
  family: "all",
  sort: "date",
  share: 1,
  hoverStorm: null,
  hoverState: null,
  focus: null,
  view3d: false,
  explain: null,
  explainMode: false,
  menuOpen: false,
  theme: initialTheme(),
  set: (p) => set(p),
}));

window.addEventListener("hashchange", () => useUI.getState().set({ route: parseHash(), hoverStorm: null, focus: null, explain: null }));

export function setTheme(t: Theme) {
  document.documentElement.dataset.theme = t;
  try {
    localStorage.setItem("theme", t);
  } catch {
    /* storage may be unavailable; the toggle still works for this visit */
  }
  useUI.getState().set({ theme: t });
}

export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
