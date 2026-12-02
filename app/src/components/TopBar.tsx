import { STATE_NAME, type StormRow } from "../lib/data";
import { date } from "../lib/format";
import { go, setTheme, useUI } from "../lib/store";
import { ChevronRight, Moon, Search, Sun } from "./Icons";

const isMac = /Mac|iPhone|iPad/.test(navigator.platform);

export function TopBar({ storm }: { storm: StormRow | null }) {
  const route = useUI((s) => s.route);
  const theme = useUI((s) => s.theme);
  const set = useUI((s) => s.set);
  return (
    <header className="topbar">
      <a className="mark" href="#/" aria-label="Storm crews: back to the US map">
        <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden="true">
          <rect width="32" height="32" rx="8" fill="var(--surface-3)" />
          <path d="M9 21h14M11 17h10M13 13h6" stroke="var(--ours)" strokeWidth="2.4" strokeLinecap="round" />
        </svg>
        <span>Storm crews</span>
      </a>
      <nav className="crumbs" aria-label="Location">
        <ChevronRight size={14} className="crumb-sep" />
        <button className="crumb" data-current={!route.state} onClick={() => go({ state: null, storm: null })}>
          United States
        </button>
        {route.state && (
          <>
            <ChevronRight size={14} className="crumb-sep" />
            <button className="crumb" data-current={!route.storm} onClick={() => go({ storm: null })}>
              {STATE_NAME[route.state]}
            </button>
          </>
        )}
        {route.storm && (
          <>
            <ChevronRight size={14} className="crumb-sep" />
            <span className="crumb" data-current="true">
              {storm ? `${storm.type}, ${date(storm.start)}` : route.storm}
            </span>
          </>
        )}
      </nav>
      <div className="topbar-actions">
        <a className="how-link" href="#/how">
          How it works
        </a>
        <button className="search-btn" onClick={() => set({ menuOpen: true })} aria-label="Search storms">
          <Search size={16} />
          <span>Search storms</span>
          <kbd>{isMac ? "⌘" : "Ctrl"} K</kbd>
        </button>
        <button
          className="icon-btn"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          title={theme === "dark" ? "Light theme (for projectors in bright rooms)" : "Dark theme"}
        >
          {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </div>
    </header>
  );
}

export { isMac };
