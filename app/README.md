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
