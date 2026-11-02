"""Train every model on the training block (2019-2022), tuned on validation (2023).

Phase 2 steps (each also runs alone with `python -m <module>`):
  outage.models.naive       climatology (mean, median) + persistence -> baselines_val.parquet
  outage.models.lgbm_point  LightGBM grid, full / pre_storm x raw / log -> models/lgbm_point/,
                            lgbm_point_*.parquet, predictions_val.parquet

Later phases add their models here (quantile ensemble, CNN, copula, restoration).
Never touches the 2024 test block: that is a separate, one-time step.
"""

from __future__ import annotations

import time

from outage.models import lgbm_point, naive

STEPS = [naive, lgbm_point]


def main() -> None:
    t0 = time.time()
    for mod in STEPS:
        t = time.time()
        print(f"\n=== {mod.__name__.split('.')[-1]}", flush=True)
        mod.main()
        print(f"({time.time() - t:.0f}s)")
    print(f"\ntrain_all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
