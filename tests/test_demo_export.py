"""Phase 9 demo export: encoding, plan playback identity, the stored-regret check, geometry."""

import numpy as np
import pandas as pd
import pytest

from outage.config import load_decision, load_demo
from outage.decision import optimizer as opt
from outage.decision.damage import DamageParams, coefficients, local_crews
from outage.demo import export as ex


def test_demo_config_loads_and_plans_exist_in_phase6():
    demo, dcfg = load_demo(), load_decision()
    pols = {p.key.split("|")[0] for p in demo.plans}
    assert pols <= set(dcfg.policies)
    assert set(demo.blocks) <= set(ex.BLOCK_YEAR)


def test_encode_series_keeps_missing_apart_from_zero():
    got = ex.encode_series(np.array([0.0, 0.12345, np.nan, 1.2, -0.1]), 10000)
    assert got == [0, 1234, -1, 10000, 0]


def test_slot_at_finds_the_peak_time_or_none():
    t = pd.date_range("2024-01-01", periods=6, freq="15min")
    assert ex.slot_at(t, pd.Timestamp("2024-01-01 00:30")) == 2
    assert ex.slot_at(t, pd.Timestamp("2024-01-02")) is None
    assert ex.slot_at(t, pd.NaT) is None


def _problem(n=6, seed=1):
    rng = np.random.default_rng(seed)
    p = DamageParams(0.6, 279.25, 0.03)
    cust = rng.integers(20_000, 400_000, n).astype(float)
    peak = rng.uniform(0, 0.3, n)
    peak[0] = 0.0  # a county with no outage
    h = rng.uniform(5, 60, n)
    return p, cust, peak, h, local_crews(cust, p), coefficients(peak, cust, h, p)


@pytest.mark.parametrize("reserve_share", [0.0, 0.4, 1.0])
def test_plan_customer_hours_sum_to_phase6_damage(reserve_share):
    p, cust, peak, h, L, A = _problem()
    B = 30.0
    x = opt.allocate(A[None], L, B * (1 - reserve_share), p.elasticity)
    z = B * reserve_share
    u, sent, hours, ch = ex.plan_detail(x, z, A, L, h, peak, cust, p, delta=0.5)
    D = opt.realized_damage(x, z, A, L, p.elasticity, 0.5)
    assert ch.sum() == pytest.approx(D, rel=1e-10)
    assert sent.sum() == pytest.approx(z, rel=1e-9, abs=1e-9)  # every held-back crew is sent
    assert np.all(sent >= -1e-12)
    np.testing.assert_allclose(u, L + x + 0.5 * sent, rtol=1e-12)
    assert hours[0] == 0.0 and ch[0] == 0.0


def _fake_plans(regret, reserve=0.0, budget=10.0, d_or=100.0):
    plans = {
        ex.ORACLE: {"damage": d_or, "regret_pct": 0.0, "reserve": 0.0},
        "dist_copula|recourse": {"damage": d_or, "regret_pct": regret, "reserve": reserve},
    }
    return {"s1": {"by_share": {1.0: {"budget": budget, "plans": plans}}}}


def _stored(regret, reserve_share=0.2):
    idx = pd.MultiIndex.from_tuples([("s1", 1.0, "dist_copula|recourse")])
    return pd.DataFrame(
        {"regret_pct": [regret], "reserve_share": [reserve_share], "oracle_damage": [100.0],
         "budget_crews": [10.0]},
        index=idx,
    )  # fmt: skip


def test_check_plans_passes_and_fails():
    out = ex.check_plans(_fake_plans(5.0, reserve=2.0), _stored(5.0), 1e-6, 1e-6)
    assert out["plans_checked"] == 1 and out["max_abs_regret_gap_pct"] == 0.0
    with pytest.raises(AssertionError):
        ex.check_plans(_fake_plans(5.1, reserve=2.0), _stored(5.0), 1e-6, 1e-6)
    with pytest.raises(AssertionError):  # reserve share differs
        ex.check_plans(_fake_plans(5.0, reserve=3.0), _stored(5.0), 1e-6, 1e-6)
    with pytest.raises(KeyError):
        ex.check_plans(_fake_plans(5.0), _stored(5.0).rename(index={"s1": "s2"}), 1e-6, 1e-6)


def test_round_helper_and_geometry_rounding():
    assert ex._r(np.array([1.23456, np.nan]), 2) == [1.23, None]
    assert ex._r(float("inf"), 2) is None
    from shapely.geometry import Polygon

    g = ex._round_geom(Polygon([(0.123456, 1.987654), (1, 0), (0, 0)]), 3)
    assert list(g.exterior.coords)[0] == (0.123, 1.988)


def test_regret_pct_matches_phase6_definition():
    got = ex.regret_pct([5.0, -1e-9, 3.0], [100.0, 50.0, 0.0])
    np.testing.assert_allclose(got, [5.0, 0.0, 0.0])


def test_check_plans_accepts_solver_noise_within_relative_tolerance():
    out = ex.check_plans(_fake_plans(25.18649797, reserve=2.0), _stored(25.18649065), 1e-6, 1e-6)
    assert out["plans_with_regret_gap_over_1e-9_pct"] == 1


def test_index_row_carries_headline_damage_and_regret():
    plans = {
        "1.0": {
            "plans": {
                "oracle": {"regret_pct": 0.0, "damage": 10.0},
                "dist_copula|recourse": {"regret_pct": 20.0, "damage": 12.0},
            }
        }
    }
    rec = {
        "id": "s",
        "year": 2024,
        "type": "High Wind",
        "family": "wind",
        "plans": plans,
        "counties": {"fips": ["34001", "42003"]},
        "total": {"actual_out": 5.0, "q": [1, 2, 3]},
        "taus": [0.05, 0.5, 0.95],
        "noaa": {"max_wind_kt": None},
        "series": {"first_event": "a", "last_event": "b"},
    }
    row = ex.index_row(rec, 1.0)
    assert row["damage"] == {"oracle": 10.0, "dist_copula|recourse": 12.0}
    assert row["states"] == ["NJ", "PA"] and row["pred_med"] == 2


def test_results_summary_copies_the_stored_phase7_rows(tmp_path, monkeypatch):
    common = {
        "run": "main",
        "elasticity": 0.6,
        "budget_kind": "share",
        "budget": 1.0,
        "restoration": "cox_ph",
        "lambda_mult": 1.0,
        "delta": 0.5,
        "truth": "model",
        "n_storms": 3,
    }
    other = {**common, "run": "delta", "delta": 0.25}
    lv = pd.DataFrame(
        [
            {
                **common,
                "name": "dist_copula|recourse",
                "total_regret_pct": 18.33,
                "lo": 15.9,
                "hi": 20.5,
            },
            {
                **other,
                "name": "dist_copula|recourse",
                "total_regret_pct": 99.0,
                "lo": 0.0,
                "hi": 1.0,
            },
        ]
    )
    gp = pd.DataFrame(
        [
            {
                **common,
                "model": m,
                "reference": r,
                "rel_pct": -4.03,
                "rel_lo": -6.0,
                "rel_hi": -2.0,
                "verdict": "model better",
            }
            for m, r in ex.MONEY_PAIRS
        ]
    )
    lv.to_parquet(tmp_path / "eval_levels_test.parquet")
    gp.to_parquet(tmp_path / "eval_gaps_test.parquet")
    monkeypatch.setattr(ex.paths, "METRICS_DIR", tmp_path)
    out = ex.results_summary(["test"])["2024"]
    assert out["n_storms"] == 3
    assert out["levels"] == [
        {"plan": "dist_copula|recourse", "share": 1.0, "pct": 18.33, "lo": 15.9, "hi": 20.5}
    ]
    assert len(out["gaps"]) == 3 and out["gaps"][2]["rel"] == -4.03
