"""Phase 6 one-time 2024 test (evaluation/final_test_decision.py): protocol pieces."""

from __future__ import annotations

import pandas as pd
import pytest

from outage import paths
from outage.evaluation import final_test_decision as ft
from outage.evaluation import regret as rg


def test_refuses_to_rerun_without_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    (tmp_path / ft.RESULT).write_bytes(b"x")
    with pytest.raises(SystemExit, match="has been run"):
        ft.main([])


def _boot(verdicts, rel):
    base = {
        "run": "main",
        "elasticity": 0.6,
        "budget_kind": "share",
        "budget": 1.0,
        "restoration": "cox_ph",
        "lambda_mult": 1.0,
        "delta": 0.5,
        "truth": "model",
    }
    rows = []
    for i, (v, r) in enumerate(zip(verdicts, rel, strict=True)):
        rows.append(
            {
                **base,
                "model": f"m{i}|recourse",
                "reference": "ref|recourse",
                "model_total_pct": 10.0,
                "reference_total_pct": 12.0,
                "rel_pct": r,
                "lo": -1.0,
                "hi": 1.0,
                "wilcoxon_p": 0.5,
                "verdict": v,
            }
        )
    return pd.DataFrame(rows)


def test_verdicts_side_by_side_flags_changes_and_reversals():
    v = _boot(["model better", "no clear difference", "reference better"], [-5, -1, 2])
    t = _boot(["model better", "model better", "model better"], [-4, -3, -2])
    out = ft.verdicts_side_by_side(v, t)
    assert list(out["changed"]) == [False, True, True]
    assert list(out["reversed"]) == [False, False, True]
    assert set(rg.KEYS) <= set(out.columns)


def test_compare_rehearsal_detects_differences():
    k = {
        c: [v]
        for c, v in zip(
            rg.KEYS, ["main", 0.6, "share", 1.0, "cox_ph", 1.0, 0.5, "model"], strict=True
        )
    }
    s = pd.DataFrame({**k, "mode": ["recourse"], "policy": ["p"], "total_regret_pct": [10.0]})
    b = _boot(["model better"], [-5])
    same = ft.compare_rehearsal({"summary": s, "bootstrap": b}, {"summary": s, "bootstrap": b})
    assert same == (0.0, 0)
    s2 = s.assign(total_regret_pct=10.1)
    b2 = b.assign(verdict="no clear difference")
    gap, n = ft.compare_rehearsal({"summary": s2, "bootstrap": b2}, {"summary": s, "bootstrap": b})
    assert gap == pytest.approx(0.01) and n == 1
