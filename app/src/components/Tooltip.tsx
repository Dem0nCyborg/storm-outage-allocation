import { useEffect, useRef } from "react";

// One floating tooltip for the whole app, driven imperatively (it moves with the pointer, so it
// must not re-render React on every mousemove).

let node: HTMLDivElement | null = null;
let hideTimer = 0;

export function showTip(content: { title: string; rows?: [string, string][]; note?: string }, x: number, y: number) {
  if (!node) return;
  window.clearTimeout(hideTimer);
  const rows = (content.rows ?? [])
    .map(([k, v]) => `<div class="tip-row"><span>${esc(k)}</span><b>${esc(v)}</b></div>`)
    .join("");
  const note = content.note ? `<div class="tip-note">${esc(content.note)}</div>` : "";
  node.innerHTML = `<div class="tip-title">${esc(content.title)}</div>${rows}${note}`;
  node.dataset.open = "true";
  moveTip(x, y);
}

export function moveTip(x: number, y: number) {
  if (!node) return;
  const r = node.getBoundingClientRect();
  const W = window.innerWidth;
  const H = window.innerHeight;
  let tx = x + 14;
  let ty = y + 14;
  if (tx + r.width > W - 8) tx = x - r.width - 14;
  if (ty + r.height > H - 8) ty = y - r.height - 14;
  node.style.transform = `translate3d(${Math.round(tx)}px, ${Math.round(ty)}px, 0)`;
}

export function hideTip() {
  if (!node) return;
  hideTimer = window.setTimeout(() => node && (node.dataset.open = "false"), 60);
}

function esc(s: string) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

export function TooltipLayer() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    node = ref.current;
    return () => void (node = null);
  }, []);
  return <div ref={ref} className="tip" role="tooltip" data-open="false" />;
}
