"""Evaluate the trained models on the validation block (run `make train` first).

Phase 2 steps (each also runs alone with `python -m <module>`):
  outage.evaluation.bootstrap   paired storm bootstrap for every configured comparison
  outage.evaluation.robustness  the same comparisons on each robustness variant (retrains them,
                                ~2 min; skip with --quick)

Later phases add CRPS / calibration (Phase 3-5) and the crew-allocation regret experiment
(Phase 6) here.
"""

from __future__ import annotations

import argparse
import time

from outage.evaluation import bootstrap, robustness


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the robustness reruns")
    a = ap.parse_args(argv)
    steps = [bootstrap] + ([] if a.quick else [robustness])
    t0 = time.time()
    for mod in steps:
        t = time.time()
        print(f"\n=== {mod.__name__.split('.')[-1]}", flush=True)
        mod.main()
        print(f"({time.time() - t:.0f}s)")
    print(f"\nrun_experiment done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
