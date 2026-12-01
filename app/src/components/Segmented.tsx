import { useLayoutEffect, useRef } from "react";

// Segmented control with a sliding thumb. The thumb moves with a CSS transition (interruptible,
// runs on the compositor); arrow keys move the selection (no animation beyond the thumb).

interface Opt {
  v: string;
  label: string;
  title?: string;
}

export function Segmented({
  label,
  value,
  options,
  onChange,
  size = "md",
}: {
  label: string;
  value: string;
  options: Opt[];
  onChange: (v: string) => void;
  size?: "sm" | "md";
}) {
  const root = useRef<HTMLDivElement>(null);
  const thumb = useRef<HTMLSpanElement>(null);

  useLayoutEffect(() => {
    const el = root.current?.querySelector<HTMLButtonElement>(`[data-v="${CSS.escape(value)}"]`);
    if (!el || !thumb.current) return;
    thumb.current.style.width = `${el.offsetWidth}px`;
    thumb.current.style.transform = `translateX(${el.offsetLeft}px)`;
  });

  return (
    <div
      ref={root}
      className="seg"
      data-size={size}
      role="radiogroup"
      aria-label={label}
      onKeyDown={(e) => {
        const i = options.findIndex((o) => o.v === value);
        const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        e.stopPropagation();
        const n = options[(i + d + options.length) % options.length];
        onChange(n.v);
        root.current?.querySelector<HTMLButtonElement>(`[data-v="${CSS.escape(n.v)}"]`)?.focus();
      }}
    >
      <span ref={thumb} className="seg-thumb" aria-hidden="true" />
      {options.map((o) => (
        <button
          key={o.v}
          data-v={o.v}
          role="radio"
          aria-checked={o.v === value}
          tabIndex={o.v === value ? 0 : -1}
          title={o.title}
          onClick={() => onChange(o.v)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
