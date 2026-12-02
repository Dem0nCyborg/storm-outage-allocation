import type { Rect } from "./camera";

// Screen layout shared by CSS (as custom properties) and the camera (the "safe" rect the map
// should fit into, clear of panels). Desktop first: the demo is shown on a laptop or projector.

export interface Layout {
  W: number;
  H: number;
  compact: boolean; // narrow screens: panels stack under the map
  panelW: number;
  dockH: number;
  gap: number;
  safe: { us: Rect; state: Rect; storm: Rect };
  /** The 3D view's canvas: the map area left of the forecast panel and above the dock. */
  stage3d: Rect;
}

export function computeLayout(W: number, H: number): Layout {
  const compact = W < 900;
  const gap = W >= 1280 ? 16 : 12;
  const top = 56;
  const panelW = compact ? W - 2 * gap : Math.round(Math.min(460, Math.max(360, W * 0.3)));
  const dockH = compact ? 0 : Math.round(Math.min(304, Math.max(276, H * 0.32)));
  if (compact) {
    const mapH = Math.round(H * 0.42);
    const r = { x: gap, y: top, w: W - 2 * gap, h: mapH - top };
    return { W, H, compact, panelW, dockH, gap, safe: { us: r, state: r, storm: r }, stage3d: { x: 0, y: 0, w: W, h: mapH } };
  }
  const left = { x: gap, w: W - panelW - 3 * gap };
  return {
    W,
    H,
    compact,
    panelW,
    dockH,
    gap,
    stage3d: { x: 0, y: 0, w: W - panelW - 2 * gap, h: H - dockH - 2 * gap },
    safe: {
      us: { x: gap, y: top + 4, w: W - 2 * gap, h: H - top - Math.min(270, H * 0.3) },
      state: { x: left.x, y: top + 8, w: left.w, h: H - top - 2 * gap },
      storm: { x: left.x, y: top + 96, w: left.w, h: H - top - 96 - dockH - 2 * gap },
    },
  };
}
