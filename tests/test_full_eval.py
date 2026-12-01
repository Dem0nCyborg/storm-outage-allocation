"""Phase 7: storm-bootstrap tables, failure analysis, crew maps, results document helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.config import PREPOSITIONED_ONLY, RECOURSE_ONLY, load_decision, load_report
from outage.evaluation import failure as fl
from outage.evaluation import final_test_failure as ftf
from outage.evaluation import full_eval as fe
from outage.evaluation import regret as rg
from outage.evaluation import results_doc as rd


def _fake_regret(n_storms=40, seed=0, budgets=(0.5, 1.0)) -> pd.DataFrame:
    """Per-storm regret rows shaped like Phase 6's, for every policy in its modes."""
    cfg = load_decision()
    rng = np.random.default_rng(seed)
    types = ["Thunderstorm Wind", "High Wind", "Winter Storm", "Tornado"]
    storms = [f"2023{i:04d}_01" for i in range(n_storms)]
    stype = {s: types[i % len(types)] for i, s in enumerate(storms)}
    rows = []
    for b in budgets:
        orc = {s: rng.uniform(1e3, 1e5) for s in storms}
        for mode in rg.MODES:
            for pol in cfg.policies:
                if pol in (RECOURSE_ONLY if mode == "prepositioned" else PREPOSITIONED_ONLY):
                    continue
                for s in storms:
                    r = orc[s] * rng.uniform(0, 0.8)
                    rows.append(
                        {
                            "run": "main",
                            "elasticity": 0.6,
                            "budget_kind": "share",
                            "budget": b,
                            "restoration": "cox_ph",
                            "lambda_mult": 1.0,
                            "delta": 0.5,
                            "truth": "model",
                            "mode": mode,
                            "policy": pol,
                            "storm_id": s,
                            "storm_type": stype[s],
                            "n_counties": 5,
                            "total_out": 1e4,
                            "oracle_damage": orc[s],
                            "regret": r,
                            "regret_pct": 100 * r / orc[s],
                        }
                    )
    return pd.DataFrame(rows)


def test_intervals_equal_phase6_bootstrap():
    reg = _fake_regret()
    boot = rg.bootstrap_regret(reg, load_decision(), n_resamples=200, seed=7)
    out = fe.bootstrap_tables(reg, load_report(), n_resamples=200, seed=7, level=0.95)
    assert fe.check_against_phase6(out["gaps"], boot) == len(boot)
    lv = out["levels"]
    assert (lv["lo"] <= lv["total_regret_pct"] + 1e-9).all()
    assert (lv["total_regret_pct"] <= lv["hi"] + 1e-9).all()


def test_check_against_phase6_raises_on_a_changed_interval():
    reg = _fake_regret()
    boot = rg.bootstrap_regret(reg, load_decision(), n_resamples=100, seed=7)
    out = fe.bootstrap_tables(reg, load_report(), n_resamples=100, seed=7, level=0.95)
    boot.loc[0, "lo"] += 0.1
    with pytest.raises(RuntimeError):
        fe.check_against_phase6(out["gaps"], boot)


def test_family_tables_cover_each_family_and_flag_thin_ones():
    reg = _fake_regret(n_storms=30)
    out = fe.bootstrap_tables(reg, load_report(), n_resamples=100, seed=1, level=0.95)
    f = out["families"]
    assert set(f["group"]) == {"convective", "wind", "winter"}
    n = f.groupby("group")["n_storms"].first()
    assert n["convective"] == 15 and n["wind"] == 8 and n["winter"] == 7
    assert not f.loc[f["group"] == "winter", "shown"].any()


def test_family_of_maps_unknown_types_to_other():
    s = pd.Series(["Tornado", "Ice Storm", "Dust Devil"])
    assert list(fe.family_of(s, load_report())) == ["convective", "winter", "other"]


def test_wilcoxon_counts_tiny_differences_as_ties():
    reg = _fake_regret(n_storms=30, budgets=(1.0,))
    same = reg[reg["policy"] == "wait_and_see"].copy()
    rec = reg[(reg["policy"] == "dist_copula") & (reg["mode"] == "recourse")].index
    bump = np.full(len(rec), 1e-12)
    bump[:3] = [0.5, -0.4, 0.3]  # three real differences, the rest floating-point noise
    reg.loc[rec, "regret_pct"] = same["regret_pct"].to_numpy() + bump
    boot = rg.bootstrap_regret(reg, load_decision(), n_resamples=50, seed=1)
    w = fe.wilcoxon_tol(reg, boot, 1e-9)
    x = w[(w["model"] == "dist_copula|recourse") & (w["reference"] == "wait_and_see|recourse")]
    assert x["wilcoxon_p_stored"].iloc[0] < 1e-3  # noise looks "significant"
    assert x["wilcoxon_p_tol"].iloc[0] > 0.5 and x["n_nonzero"].iloc[0] == 3


def test_holm_matches_hand_computation():
    got = fl.holm([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(got, [0.04, 0.09, 0.09, 0.2])


def test_outcome_uses_the_tie_tolerance():
    d = pd.Series([1e-12, -1e-12, 0.5, -0.5])
    assert list(fl.outcome(d, 1e-9)) == ["tied", "tied", "lost", "won"]


def test_storm_features_on_a_hand_built_storm():
    rows = pd.DataFrame(
        {
            "storm_id": "20230101_01",
            "fips": ["34001", "34003", "36001", "42001"],
            "out_true": [100.0, 100.0, 100.0, 100.0],
            "out_med": [10.0, 20.0, 30.0, 40.0],
            "out_point": [40.0, 30.0, 20.0, 10.0],
            "q50": [0.01, 0.01, 0.01, 0.01],
            "q90": [0.04, 0.04, 0.04, 0.04],
        }
    )
    storms = pd.DataFrame(
        {
            "storm_id": ["20230101_01"],
            "n_counties": [4],
            "storm_type": ["High Wind"],
            "total_out": [400.0],
        }
    )
    f = fl.storm_features(rows, storms, load_report()).iloc[0]
    assert f["concentration"] == pytest.approx(1.0)  # even outage
    assert f["forecast_concentration"] == pytest.approx(4 * (0.01 + 0.04 + 0.09 + 0.16))
    assert np.isnan(f["rank_skill_median"])  # actual outage constant: no ranking
    assert f["county_spread"] == pytest.approx(np.log(0.0401 / 0.0101))
    assert f["surprise"] == pytest.approx(np.log(401 / 101))
    assert f["state"] == "NJ" and f["family"] == "wind" and f["season"] == "winter"


def test_storm_features_refuse_disagreeing_totals():
    rows = pd.DataFrame(
        {
            "storm_id": "s",
            "fips": ["34001", "34003", "34005"],
            "out_true": [1.0, 2.0, 3.0],
            "out_med": [1.0, 2.0, 3.0],
            "out_point": [1.0, 2.0, 3.0],
            "q50": 0.1,
            "q90": 0.2,
        }
    )
    storms = pd.DataFrame(
        {"storm_id": ["s"], "n_counties": [3], "storm_type": ["Tornado"], "total_out": [7.0]}
    )
    with pytest.raises(ValueError, match="disagree"):
        fl.storm_features(rows, storms, load_report())


def test_hypotheses_are_declared_once_each_with_known_features():
    fc = load_report().failure
    assert [h.id for h in fc.hypotheses] == ["H1", "H2", "H3", "H4", "H5"]


def test_final_failure_refuses_to_rerun_without_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    (tmp_path / ftf.RESULT).write_bytes(b"x")
    with pytest.raises(SystemExit, match="has been run"):
        ftf.main([])


def test_side_by_side_flags_direction():
    k = {"model": "a", "reference": "b", "feature": "concentration", "headline": True}
    v = pd.DataFrame(
        [
            {
                **k,
                "id": "H1",
                "direction": "positive",
                "n_storms": 10,
                "rho": 0.3,
                "p_one_sided": 0.01,
                "p_holm": 0.02,
                "holds": True,
            }
        ]
    )
    t = v.assign(rho=-0.1, holds=False)
    out = ftf.side_by_side(v, t)
    assert not out["same_direction_2024"].iloc[0]


def test_results_doc_hides_comparisons_identical_by_construction():
    assert not rd.informative("point_lgbm|recourse", "point_lgbm|prepositioned")
    assert not rd.informative("point_lgbm|recourse", "population|recourse")
    assert rd.informative("dist_copula|recourse", "dist_copula|prepositioned")
    assert rd.mode_label("dist_copula|recourse", "dist_copula|prepositioned").startswith("held")
    assert rd.md(pd.DataFrame({"a": [1, None]})).splitlines()[-1] == "|  |"


def test_crew_plans_spend_the_budget_and_the_oracle_has_no_regret():
    from outage.decision.inputs import Storm
    from outage.viz import crew_maps as cm

    rng = np.random.default_rng(3)
    n, S = 6, 300
    true = rng.uniform(0.005, 0.2, n)
    scen = np.clip(true * np.exp(rng.normal(0, 0.8, (S, n))), 0, 1)
    curves = {r: np.tile(np.linspace(5, 40, 41), (n, 1)) for r in ("cox_ph", "lgbm_log")}
    st = Storm(
        "s",
        np.array([f"3400{i}" for i in range(n)]),
        rng.uniform(2e4, 3e5, n),
        true,
        {"point_lgbm": np.median(scen, 0)[None], "dist_copula": scen},
        np.median(scen, 0),
        curves,
        np.full(n, np.nan),
        "Tornado",
    )
    plans = cm.storm_plans(st, {"local_capacity": 0.0283, "customers_per_crew": 279.25})
    B = plans["budget"]
    assert plans["oracle"]["regret_pct"] == pytest.approx(0.0, abs=1e-9)
    for k in ("oracle", "point_lgbm", "dist_copula", "dist_copula|recourse"):
        p = plans[k]
        assert p["regret_pct"] >= 0
        assert p["x"].sum() + p["reserve"] == pytest.approx(B, rel=1e-6)
