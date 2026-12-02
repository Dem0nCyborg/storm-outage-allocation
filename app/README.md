# Live demo

A static web app (Vite + React + TypeScript). It never fits or runs a model: it reads the files in
`public/data/`, which `make demo-data` writes from the stored Phase 3-6 results (see
`docs/decisions.md`, Phase 9).

```bash
make demo-data   # once, on the machine with the models: writes app/public/data/
make app         # builds the page and serves it on http://localhost:4173
make app-dev     # development server with hot reload on http://localhost:5173
```

Keys: `⌘K` / `Ctrl K` search, `Esc` up a level, `Space` play or pause, `←` `→` one hour
(`Shift`: six), `Home` / `End`, `1`–`5` crew budget (¼× … 4×). Deep links: `#/PA`,
`#/NJ/20240809_01`; the browser's back button zooms back out.

## Explanations and follow-up questions

Click any county row, county on the map, plan card or the storm totals for a plain-language
explanation built from the storm's own numbers (no model involved). Dotted-underlined terms open
their definitions (`src/lib/glossary.ts`). `?` outlines everything that can be explained.

Optional: a "Ask a follow-up" box answered by Gemini through a local proxy (`server/ask.ts`, run by
Vite under `make app` / `make app-dev`). Put the key in the repository's `.env` (git-ignored):

```bash
cp .env.example .env    # then set GEMINI_API_KEY=...
make app
```

The key stays on the server side. The model sees only the explanation on screen and a fixed
background; every number in its answer must appear there (`server/numbers.ts`), otherwise it is
asked once more and then refused. Without a key the box is hidden and everything else works.
`npm test` runs the number-check tests.
