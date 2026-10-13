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
