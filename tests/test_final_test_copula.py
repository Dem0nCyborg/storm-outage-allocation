"""Phase 4 one-time 2024 test (evaluation/final_test_copula.py): protocol pieces."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.config import load_copula, load_lgbm_quantile
from outage.evaluation import final_test_copula as ft
from outage.models import copula as cop


def test_refuses_to_rerun_without_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    (tmp_path / ft.RESULT).write_bytes(b"x")
    with pytest.raises(SystemExit, match="has been run"):
        ft.main([])


def test_validation_pits_have_the_training_layout():
    cfg, qcfg = load_copula(), load_lgbm_quantile()
    taus = list(qcfg.quantiles)
    qc = cop.qcols(cfg.marginal, taus)
    rng = np.random.default_rng(0)
    val = pd.DataFrame(
        {
            "storm_id": ["a", "a", "b"],
            "fips": ["1", "2", "1"],
            "issue_time": pd.Timestamp("2023-05-01", tz="UTC"),
            "peak_frac": [0.0, 0.05, 0.5],
        }
    )
    val[qc] = np.cumsum(rng.uniform(0.001, 0.02, (3, len(taus))), axis=1)
    p = ft.val_pits(val, cfg, qcfg)
    assert list(p.columns) == ["storm_id", "fips", "issue_time", "peak_frac", "fold", "lo", "hi"]
    assert set(p["fold"]) == {2023}
    assert p.loc[0, "lo"] == 0 and p.loc[2, "hi"] == 1  # below the 5% / above the 99% quantile


def test_verdicts_side_by_side_flags_changes_and_reversals():
    k = {"model": ["x", "x", "x"], "reference": ["i", "i", "i"], "metric": ["a", "b", "c"]}
    v = pd.DataFrame(
        {
            **k,
            "rel_pct": [-5, -1, 2],
            "verdict": ["model better", "no clear difference", "reference better"],
        }
    )
    t = pd.DataFrame(
        {
            **k,
            "rel_pct": [-4, -3, -2],
            "lo": 0,
            "hi": 0,
            "model_better_pct": 50,
            "verdict": ["model better", "model better", "model better"],
        }
    )
    s = ft.verdicts_side_by_side(v, t)
    assert list(s["changed"]) == [False, True, True]
    assert list(s["reversed"]) == [False, False, True]
