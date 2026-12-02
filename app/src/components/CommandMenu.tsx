import { Command } from "cmdk";
import { useEffect, useMemo } from "react";
import { MODELLED, STATE_NAME, prefetchStorm, type StormRow } from "../lib/data";
import { date, short } from "../lib/format";
import { go, useUI } from "../lib/store";
import { Search } from "./Icons";

// ⌘K: jump to any state or storm. Opening and closing are not animated: it is used often and
// from the keyboard.
export function CommandMenu({ storms }: { storms: StormRow[] }) {
  const open = useUI((s) => s.menuOpen);
  const route = useUI((s) => s.route);
  const set = useUI((s) => s.set);
  const byYear = useMemo(
    () => [2024, 2023].map((y) => ({ y, rows: storms.filter((s) => s.year === y).sort((a, b) => b.out - a.out) })),
    [storms],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        set({ menuOpen: !useUI.getState().menuOpen });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [set]);

  const pick = (state: string, storm: string | null) => {
    set({ menuOpen: false });
    go({ state, storm });
  };

  return (
    <Command.Dialog
      open={open}
      onOpenChange={(o) => set({ menuOpen: o })}
      label="Search states and storms"
      className="cmdk"
      overlayClassName="cmdk-overlay"
      contentClassName="cmdk-content"
      loop
      filter={(value, search) => {
        const v = value.toLowerCase();
        const words = search.toLowerCase().split(/\s+/).filter(Boolean);
        return words.every((w) => v.includes(w)) ? 1 : 0;
      }}
    >
      <div className="cmdk-input">
        <Search size={17} />
        <Command.Input placeholder="Search storms by date, type or state…" autoFocus />
        <kbd>esc</kbd>
      </div>
      <Command.List>
        <Command.Empty>No storm matches. Try a month (“aug 2024”), a type (“winter”) or a state (“NJ”).</Command.Empty>
        <Command.Group heading="States">
          {MODELLED.map((s) => (
            <Command.Item key={s} value={`state ${STATE_NAME[s]} ${s}`} onSelect={() => pick(s, null)}>
              <span>{STATE_NAME[s]}</span>
              <span className="muted">{storms.filter((x) => x.states.includes(s)).length} storms</span>
            </Command.Item>
          ))}
        </Command.Group>
        {byYear.map(({ y, rows }) => (
          <Command.Group key={y} heading={y === 2024 ? "2024 storms · test year" : "2023 storms · validation"}>
            {rows.map((s) => (
              <Command.Item
                key={s.id}
                value={`${s.id} ${date(s.start)} ${new Date(s.start).toLocaleDateString("en-US", { month: "long" })} ${s.type} ${s.family} ${s.states.join(" ")}`}
                onSelect={() => pick(route.state && s.states.includes(route.state) ? route.state : s.states[0], s.id)}
                onPointerEnter={() => prefetchStorm(s.id)}
              >
                <span className="ci-main">
                  <span>{s.type}</span>
                  <span className="muted">{date(s.start)}</span>
                </span>
                <span className="ci-meta muted">
                  {s.states.join(" · ")} · <span className="num">{short(s.out)}</span> out
                </span>
              </Command.Item>
            ))}
          </Command.Group>
        ))}
      </Command.List>
      <div className="cmdk-foot muted">
        <span>
          <kbd>↑</kbd>
          <kbd>↓</kbd> move
        </span>
        <span>
          <kbd>↵</kbd> open
        </span>
        <span>
          <kbd>esc</kbd> close
        </span>
      </div>
    </Command.Dialog>
  );
}
