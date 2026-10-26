"""Phase 1 pipeline: raw files -> data/processed/panel.parquet.

Steps (each is also runnable on its own with `python -m outage.data.<step>`):
  reference -> rebuild_grid -> noaa -> storm_windows -> reverse_check -> labels -> coverage
  -> panel

The weather download (`make weather`) is separate because it needs the internet and is slow;
run it once after the storm windows exist. Without it, pass --allow-missing-weather.
"""

from __future__ import annotations

import sys
import time

from outage.data import (
    coverage,
    labels,
    noaa,
    panel,
    rebuild_grid,
    reference,
    reverse_check,
    storm_windows,
)

STEPS = [reference, rebuild_grid, noaa, storm_windows, reverse_check, labels, coverage]


def main() -> None:
    for mod in STEPS:
        t = time.time()
        print(f"\n=== {mod.__name__.split('.')[-1]}")
        mod.main()
        print(f"({time.time() - t:.0f}s)")
    print("\n=== panel")
    sys.argv = [sys.argv[0], *[a for a in sys.argv[1:] if a == "--allow-missing-weather"]]
    panel.main()


if __name__ == "__main__":
    main()
