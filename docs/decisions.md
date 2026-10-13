# Decision log

One entry per non-obvious choice. Newest at the top. The report's methodology section is this file reorganized.

Template:

```
## YYYY-MM-DD — <decision>
What we chose and why. Numbers if any (rows excluded, % of data).
Alternative considered: ... and why not.
```

---

## 2026-10-13 — Phase 0 setup choices
- States are identified by **2-digit FIPS** (34/36/42), never by name: names differ across EAGLE-I, NOAA and Census files.
- EAGLE-I FIPS are stored as **5-char zero-padded strings**. CSV sniffers read `01001` as integer `1001`.
- EAGLE-I parquet is written **per year** (`eaglei_{year}.parquet`), not one file, so a single bad year can be re-converted and inspected.
- `torch` is **deferred to Phase 3** to keep the base environment light (CUDA wheels are ~2 GB on Linux).
- Linting: ruff + black via pre-commit, plus a 2 MB large-file guard so data can't be committed by accident.

## OPEN — to settle before Phase 1
- [ ] Timezone of EAGLE-I `run_start_time` (check against the Isaias landfall time).
- [ ] Which EAGLE-I years carry a per-county customer total; fallback source if none.
- [ ] Lead-time rule vs. weather source (observed reanalysis as a "perfect forecast" assumption vs. archived forecasts).

## 2026-10-13 — EAGLE-I conversion findings
- All six years converted to per-year parquet (2019–2024, ~150M rows total).
- 2019–2022 contain rows with a BLANK customers-out field (4–8% of rows per year;
  2020 study states: PA 42,145 / NY 7,454 / NJ 7,476). Verified these are blank in the
  source CSV, not parse failures. Kept as NULL. Treated as "not observed", never zero —
  distinct from absent rows (which EAGLE-I omits when the count is zero).
- 2019–2021 files end at Dec 31 00:00 (only the midnight snapshot on Dec 31).
- 2022 file ends 2022-11-12 18:30. No data Nov 13 – Dec 31 2022; storms in that gap
  (incl. Winter Storm Elliott, Dec 23–26) are out of scope.
- 2023 and 2024 have no blanks and run to Dec 31 23:45. 2024 adds `total_customers`
  (renamed customers column: `sum` → `customers_out`).

   - Isaias plot (results/figures/phase0_isaias_gate.png): sharp rise 15–19 UTC Aug 4, 4–5 day
     restoration tail. Some flat plateaus suggest stale utility feeds — watch for this when
     computing restoration_hours in Phase 1.
