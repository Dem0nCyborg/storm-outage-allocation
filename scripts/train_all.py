"""Train every model on the training block (2019-2022), tuned on validation (2023).

Steps, in order (each also runs alone with `python -m <module>`):
  outage.models.naive       Phase 2: climatology (mean, median) + persistence -> baselines_val
  outage.models.lgbm_point  Phase 2: LightGBM grid, full / pre_storm x raw / log ->
                            models/lgbm_point/, lgbm_point_*.parquet, predictions_val.parquet
  outage.models.quantile    Phase 3: quantile LightGBM, 5-seed ensembles, conformal correction,
                            CRPS + coverage bootstrap -> quantile_*.parquet, conformal_*.parquet,
                            crps_bootstrap_val.parquet (~10 min; reads the two steps above)

`--quick` stops after Phase 2 (skips the quantile step). Later phases add their models here
(CNN, copula, restoration). Never touches the 2024 test block: that is a separate, one-time step.
"""

from __future__ import annotations

import argparse
import time

from outage.models import lgbm_point, naive, quantile

STEPS = [naive, lgbm_point, quantile]
QUICK = [naive, lgbm_point]  # --quick: Phase 2 only


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the Phase 3 quantile step")
    a = ap.parse_args(argv)
    t0 = time.time()
    for mod in QUICK if a.quick else STEPS:
        t = time.time()
        print(f"\n=== {mod.__name__.split('.')[-1]}", flush=True)
        mod.main()
        print(f"({time.time() - t:.0f}s)")
    print(f"\ntrain_all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
