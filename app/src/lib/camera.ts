import { gsap } from "gsap";
import { interpolateZoom, type ZoomView } from "d3-interpolate";
import type { BBox } from "./geo";
import { reducedMotion } from "./store";

// The map camera. One <g> carries `translate(x,y) scale(k)`; flights go through van Wijk's
// smooth zoom (d3.interpolateZoom), so a jump across the map pulls back before it dives in.
// Interruptible: a new flight starts from wherever the camera is on screen right now.

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const cam = { x: 0, y: 0, k: 1 };
let el: SVGGElement | null = null;
let flight: gsap.core.Tween | null = null;
const listeners = new Set<(k: number) => void>();

export function attachCamera(g: SVGGElement | null) {
  el = g;
  apply();
}
export const onZoom = (f: (k: number) => void) => (listeners.add(f), () => listeners.delete(f));

function apply() {
  if (!el) return;
  el.setAttribute("transform", `translate(${cam.x.toFixed(2)},${cam.y.toFixed(2)}) scale(${cam.k.toFixed(5)})`);
  el.style.setProperty("--k", String(cam.k));
  listeners.forEach((f) => f(cam.k));
}

/** The view [cx, cy, width] (world units) that fits `box` inside the screen rect `safe`. */
function viewFor(box: BBox, safe: Rect, pad: number): ZoomView {
  const [[x0, y0], [x1, y1]] = box;
  const bw = Math.max(x1 - x0, 1);
  const bh = Math.max(y1 - y0, 1);
  const w = Math.max(bw, (bh * safe.w) / safe.h) * pad;
  return [(x0 + x1) / 2, (y0 + y1) / 2, w];
}

function camFor(v: ZoomView, safe: Rect) {
  const k = safe.w / v[2];
  return { k, x: safe.x + safe.w / 2 - k * v[0], y: safe.y + safe.h / 2 - k * v[1] };
}

function currentView(safe: Rect): ZoomView {
  const w = safe.w / cam.k;
  return [(safe.x + safe.w / 2 - cam.x) / cam.k, (safe.y + safe.h / 2 - cam.y) / cam.k, w];
}

export function flyTo(box: BBox, safe: Rect, opts: { animate?: boolean; pad?: number; onDone?: () => void } = {}) {
  const target = viewFor(box, safe, opts.pad ?? 1.12);
  flight?.kill();
  if (!opts.animate || reducedMotion() || !el) {
    Object.assign(cam, camFor(target, safe));
    apply();
    opts.onDone?.();
    return;
  }
  const from = currentView(safe);
  const interp = (interpolateZoom as unknown as { rho: (r: number) => typeof interpolateZoom }).rho(1.2)(from, target);
  const duration = Math.min(1.25, Math.max(0.7, interp.duration / 1400));
  const p = { t: 0 };
  flight = gsap.to(p, {
    t: 1,
    duration,
    ease: "power3.inOut",
    onUpdate: () => {
      Object.assign(cam, camFor(interp(p.t), safe));
      apply();
    },
    onComplete: () => {
      flight = null;
      opts.onDone?.();
    },
  });
}

export const isFlying = () => flight !== null;
