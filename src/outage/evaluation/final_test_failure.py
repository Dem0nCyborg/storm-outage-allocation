"""The one-time 2024 test of the Phase 7 failure hypotheses. Run it ONCE.

Same protocol as the Phase 2-6 tests; nothing here is chosen on 2024:

1. **Frozen:** ``config/report.yaml`` (hypotheses, features, headline setting, test, Holm at
   ``alpha``) as declared from 2023 (decisions.md 2026-11-30), and this code. The stored 2023
   files (``failure_*_val.parquet``) must be reproduced by the same code before 2024 is run.
2. **2024 inputs:** the stored Phase 6 2024 regret (``decision_*_test.parquet``) and the Phase
   3 / Phase 2 2024 forecast files the decision layer used.
3. Each hypothesis: one-sided Spearman at the headline setting, Holm over the hypotheses; next
   to its 2023 value. Also the descriptive breakdowns for 2024.

``--rehearse`` runs 2023 through the 2024 path and writes nothing; it must reproduce the stored
2023 files. Refuses to overwrite an existing 2024 result unless ``--rerun`` is given.

Run: ``python -m outage.evaluation.final_test_failure`` (``make final-failure``).
Writes results/metrics/failure_{features,describe,hypotheses}_test.parquet and
failure_final_summary_test.parquet.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.evaluation import failure as fl

RESULT = "failure_final_summary_test.parquet"


def side_by_side(val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    k = ["id", "model", "reference", "feature", "direction"]
    v = val[val["headline"]][[*k, "n_storms", "rho", "p_one_sided", "p_holm", "holds"]]
    t = test[test["headline"]][[*k, "n_storms", "rho", "p_one_sided", "p_holm", "holds"]]
    out = v.merge(t, on=k, suffixes=("_2023", "_2024"), validate="1:1")
    sign = np.where(out["direction"] == "positive", 1, -1)
    out["same_direction_2024"] = sign * out["rho_2024"] > 0
    return out


def compare(new: dict, old: dict) -> float:
    """Largest absolute gap in rho and features between a rehearsal and the stored 2023."""
    a = new["hypotheses"].set_index(["id", "restoration", "budget"])["rho"]
    b = old["hypotheses"].set_index(["id", "restoration", "budget"])["rho"].reindex(a.index)
    num = [c for c in new["features"].columns if new["features"][c].dtype.kind == "f"]
    fa = new["features"].set_index("storm_id")[num]
    fb = old["features"].set_index("storm_id")[num].reindex(fa.index)
    return float(max(np.nanmax(np.abs(a - b)), np.nanmax(np.abs(fa.to_numpy() - fb.to_numpy()))))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="overwrite an existing 2024 result")
    ap.add_argument(
        "--rehearse",
        action="store_true",
        help="2023 stands in for the test year; nothing is written",
    )
    a = ap.parse_args(argv)
    m = paths.METRICS_DIR
    if not a.rehearse and (m / RESULT).exists() and not a.rerun:
        raise SystemExit(
            f"{RESULT} exists: the 2024 failure test has been run. Use --rerun only for a "
            "deliberate, logged rerun."
        )
    val = fl.read("val")
    if a.rehearse:
        t = fl.run_block("val")
        gap = compare(t, val)
        fl.report(t, "2023 (rehearsal)")
        print(f"\nrehearsal vs stored 2023: largest gap {gap:.2e}; nothing written")
        if gap > 1e-9:
            raise SystemExit("rehearsal does not reproduce 2023: investigate before testing")
        return
    gap = compare(fl.run_block("val"), val)
    if gap > 1e-9:
        raise SystemExit(f"stored 2023 failure files are not reproduced (gap {gap:.2e})")
    t = fl.run_block("test")
    fl.write(t, "test")
    s = side_by_side(val["hypotheses"], t["hypotheses"])
    s.assign(config_hash=t["hash"]).to_parquet(m / RESULT, index=False, compression="zstd")
    fl.report(t, "2024")
    pd.set_option("display.width", 200)
    print("\nDeclared hypotheses, 2023 -> 2024 (headline setting, one-sided, Holm):")
    cols = [
        "id",
        "feature",
        "direction",
        "rho_2023",
        "p_holm_2023",
        "rho_2024",
        "p_one_sided_2024",
        "p_holm_2024",
        "holds_2024",
        "same_direction_2024",
    ]
    print(s[cols].to_string(index=False))
    print(f"\n{int(s['holds_2024'].sum())} of {len(s)} hypotheses hold on 2024")
    print(f"wrote failure_*_test.parquet and {RESULT}")


if __name__ == "__main__":
    main()
