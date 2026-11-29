"""The one-time 2024 test of the Phase 6 decision layer. Run it ONCE, after Phase 6 is settled.

Same protocol as the Phase 2-5 tests; nothing here is chosen on 2024:

1. **Frozen:** ``config/decision.yaml`` and the code as they produced the 2023 files; the config
   hash of every ``decision_*_val.parquet`` must equal the current one.
2. **2024 inputs:** the Phase 3 2024 forecasts (trained on 2019-2023, ``quantile_predictions_test``,
   ``predictions_test``), the Phase 4 copula refitted on 2019-2023 (``fit_final_random.npz``), the
   Phase 5 restoration models refitted on 2019-2023 (``final_<model>.pkl``). The training
   constants (own-crew capacity, customers per crew) stay the 2019-2022 values, as declared.
3. The whole matrix, the same summaries and storm bootstrap; each verdict next to its 2023
   verdict (changed / reversed).

``--rehearse`` runs the pipeline with 2023 standing in for the test year and writes nothing; it
must reproduce the stored 2023 results. Refuses to overwrite an existing 2024 result unless
``--rerun`` is given.

Run: ``python -m outage.evaluation.final_test_decision`` (``make final-decision``).
Writes to results/metrics/: decision_{regret,storms,summary,bootstrap,robustness}_test.parquet,
decision_final_summary_test.parquet.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.evaluation import decision_val as dv
from outage.evaluation import regret as rg

RESULT = "decision_final_summary_test.parquet"


def verdicts_side_by_side(val_boot: pd.DataFrame, test_boot: pd.DataFrame) -> pd.DataFrame:
    k = [*rg.KEYS, "model", "reference"]
    v = val_boot[[*k, "rel_pct", "verdict"]].rename(
        columns={"rel_pct": "rel_pct_2023", "verdict": "verdict_2023"}
    )
    t = test_boot[
        [
            *k,
            "model_total_pct",
            "reference_total_pct",
            "rel_pct",
            "lo",
            "hi",
            "wilcoxon_p",
            "verdict",
        ]
    ].rename(columns={"rel_pct": "rel_pct_2024", "verdict": "verdict_2024"})
    out = v.merge(t, on=k, how="inner", validate="1:1")
    out["changed"] = out["verdict_2023"] != out["verdict_2024"]
    opposite = {("model better", "reference better"), ("reference better", "model better")}
    out["reversed"] = [
        (a, b) in opposite for a, b in zip(out["verdict_2023"], out["verdict_2024"], strict=True)
    ]
    return out


def compare_rehearsal(new: dict, old: dict) -> tuple[float, int]:
    """(largest relative gap in total regret %, verdicts that differ) between a rehearsal and the
    stored 2023 results."""
    k = [*rg.KEYS, "mode", "policy"]
    a = new["summary"].set_index(k)["total_regret_pct"]
    b = old["summary"].set_index(k)["total_regret_pct"].reindex(a.index)
    gap = float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
    kb = [*rg.KEYS, "model", "reference"]
    va = new["bootstrap"].set_index(kb)["verdict"]
    vb = old["bootstrap"].set_index(kb)["verdict"].reindex(va.index)
    return gap, int((va != vb).sum())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="overwrite an existing 2024 result")
    ap.add_argument(
        "--rehearse",
        action="store_true",
        help="2023 stands in for the test year; nothing is written",
    )
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args(argv)
    m = paths.METRICS_DIR
    if not a.rehearse and (m / RESULT).exists() and not a.rerun:
        raise SystemExit(
            f"{RESULT} exists: the 2024 decision test has been run. Use --rerun "
            "only for a deliberate, logged rerun."
        )
    h = dv.decision_hash()
    val = dv.read("val", h)  # refuses 2023 files made under another config

    if a.rehearse:
        t = dv.run_block("val", a.processes)
        gap, n_diff = compare_rehearsal(t, val)
        dv.report(t, "2023 (rehearsal)")
        print(
            f"\nrehearsal vs stored 2023: largest relative gap in total regret {gap:.2e}, "
            f"{n_diff} of {len(t['bootstrap'])} verdicts differ"
        )
        print("rehearsal: nothing written")
        if gap > 1e-6 or n_diff:
            raise SystemExit("rehearsal does not reproduce 2023: investigate before testing")
        return

    t = dv.run_block("test", a.processes)
    summary = verdicts_side_by_side(val["bootstrap"], t["bootstrap"])
    dv.write(t, "test", h)
    summary.assign(config_hash=h).to_parquet(m / RESULT, index=False, compression="zstd")
    dv.report(t, "2024")
    main_ = summary[summary["run"] == "main"]
    for name, x in (("main run", main_), ("all runs", summary)):
        print(
            f"\n{name}: {len(x)} verdicts, {(~x['changed']).sum()} same, "
            f"{x['changed'].sum()} changed, {x['reversed'].sum()} reversed"
        )
    rob = pd.merge(
        dv.read("val", h)["robustness"],
        t["robustness"],
        on=["model", "reference"],
        suffixes=("_2023", "_2024"),
    )
    cols = [
        "model",
        "reference",
        "model_better_2023",
        "reference_better_2023",
        "robust_2023",
        "model_better_2024",
        "reference_better_2024",
        "robust_2024",
    ]
    print("\nMain-run verdict counts (of 30 settings), 2023 vs 2024:")
    print(rob[cols].to_string(index=False))
    print(f"\nwrote decision_*_test.parquet and {RESULT} (config {h})")


if __name__ == "__main__":
    main()
