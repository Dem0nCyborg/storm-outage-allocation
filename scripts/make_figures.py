"""All figures, from the trained models and saved predictions (run `make train` first).

  SHAP importance       results/figures/importance_full_{raw,log}.png
  predicted vs actual   results/figures/maps/<storm>_lgbm_full_raw.png (12 largest 2023 storms)
  interactive playback  results/figures/playback/<storm>.html (Isaias + 3 largest 2023 storms)
  storm video           results/figures/animations/20200804_02.mp4 (~1 min; skip with --no-video)
  calibration (Phase 3) results/figures/calibration_val.png (after outage.models.quantile)

Each also runs alone: `python -m outage.viz.{importance,maps,playback,animate,calibration} --help`.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from outage import paths
from outage.viz import animate, calibration, importance, maps, playback

N_PLAYBACK = 3  # largest validation storms that get an interactive page, besides Isaias


def playback_storms() -> list[str]:
    pred = pd.read_parquet(paths.METRICS_DIR / "predictions_val.parquet")
    customers = pd.read_parquet(paths.COUNTY_REF).set_index("fips")["total_customers"]
    return [animate.DEFAULT_STORM, *maps.largest_storms(pred, customers, N_PLAYBACK)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--no-video", action="store_true", help="skip the MP4 (the slowest step)")
    a = ap.parse_args(argv)
    steps = [
        ("importance", lambda: importance.main([])),
        ("maps", lambda: maps.main([])),
        ("playback", lambda: playback.main(playback_storms())),
        ("calibration", lambda: calibration.main([])),
    ]
    if not a.no_video:
        steps.append(("animate", lambda: animate.main([])))
    t0 = time.time()
    for name, run in steps:
        t = time.time()
        print(f"\n=== {name}", flush=True)
        run()
        print(f"({time.time() - t:.0f}s)")
    print(f"\nmake_figures done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
