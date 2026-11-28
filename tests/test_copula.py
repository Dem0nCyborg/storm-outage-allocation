"""Phase 4 copula: percentiles (PIT) of outcomes under the quantile forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from outage.config import CopulaCfg, load_copula, load_lgbm_quantile
from outage.evaluation import conformal as cp
from outage.evaluation.crps import quantile_function
from outage.models import copula as cop

TAUS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


def _forecasts(n, rng, zero_share=0.0):
    """Strictly increasing quantiles per row, a share of rows with the lowest levels at zero."""
    Q = np.cumsum(rng.uniform(0.001, 0.02, size=(n, len(TAUS))), axis=1)
    z = rng.random(n) < zero_share
    Q[z, :3] = 0.0
    return Q


# ---------------------------------------------------------------- pit_bounds
def test_pit_inverts_the_quantile_function_on_increasing_parts():
    rng = np.random.default_rng(0)
    Q = _forecasts(500, rng)
    tau = rng.uniform(TAUS[0], TAUS[-1], 500)
    y = np.array([quantile_function(Q[i : i + 1], TAUS, [tau[i]])[0, 0] for i in range(500)])
    lo, hi = cop.pit_bounds(y, Q, TAUS)
    np.testing.assert_allclose(lo, tau, atol=1e-12)
    np.testing.assert_allclose(hi, tau, atol=1e-12)


def test_pit_at_a_knot_is_its_level():
    Q = np.array([[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]])
    for j, t in enumerate(TAUS):
        lo, hi = cop.pit_bounds([Q[0, j]], Q, TAUS)
        if j == 0:  # the 5% mass sits at the 5% quantile: [0, 0.05]
            assert (lo[0], hi[0]) == (0.0, pytest.approx(t))
        elif j == len(TAUS) - 1:
            assert (lo[0], hi[0]) == (pytest.approx(t), 1.0)
        else:
            assert lo[0] == pytest.approx(t) and hi[0] == pytest.approx(t)


def test_outcomes_beyond_the_outer_quantiles_get_the_tail_interval():
    Q = np.array([[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]] * 2)
    lo, hi = cop.pit_bounds([0.0, 0.5], Q, TAUS)
    assert (lo[0], hi[0]) == (0.0, pytest.approx(0.05))
    assert (lo[1], hi[1]) == (pytest.approx(0.99), 1.0)


def test_outcome_on_a_tie_gets_the_whole_tied_range():
    # forecast of exactly zero up to the 25% level, outcome zero: percentile anywhere in [0, 0.25]
    Q = np.array([[0.0, 0.0, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05]])
    lo, hi = cop.pit_bounds([0.0], Q, TAUS)
    assert (lo[0], hi[0]) == (0.0, pytest.approx(0.25))
    # tie inside: levels 50% and 75% equal, outcome there
    Q = np.array([[0.0, 0.01, 0.02, 0.03, 0.03, 0.04, 0.05, 0.06]])
    lo, hi = cop.pit_bounds([0.03], Q, TAUS)
    assert (lo[0], hi[0]) == (pytest.approx(0.5), pytest.approx(0.75))


def test_pit_bounds_are_ordered_and_inside_unit_interval():
    rng = np.random.default_rng(1)
    Q = _forecasts(2000, rng, zero_share=0.3)
    y = np.where(rng.random(2000) < 0.1, 0.0, rng.uniform(0, 0.2, 2000))
    lo, hi = cop.pit_bounds(y, Q, TAUS)
    assert np.all((0 <= lo) & (lo <= hi) & (hi <= 1))


def test_unsorted_quantiles_are_sorted_first():
    Q = np.array([[0.02, 0.01, 0.03, 0.04, 0.06, 0.05, 0.07, 0.08]])
    a = cop.pit_bounds([0.055], Q, TAUS)
    b = cop.pit_bounds([0.055], np.sort(Q, axis=1), TAUS)
    assert a == b


def test_pit_bounds_rejects_bad_shapes():
    with pytest.raises(ValueError):
        cop.pit_bounds([0.1, 0.2], np.zeros((3, len(TAUS))), TAUS)
    with pytest.raises(ValueError):
        cop.pit_bounds([0.1], np.zeros((1, 2)), [0.5, 0.4])


# ---------------------------------------------------------------- calibrated -> uniform PITs
def _calibrated_draws(n, rng):
    """Outcomes drawn from each row's own forecast (flat tails and zero ties included)."""
    Q = _forecasts(n, rng, zero_share=0.3)
    tau = rng.random(n)
    y = np.array([quantile_function(Q[i : i + 1], TAUS, [tau[i]])[0, 0] for i in range(n)])
    return Q, y


def test_randomized_pit_is_uniform_for_a_calibrated_forecast():
    rng = np.random.default_rng(2)
    Q, y = _calibrated_draws(8000, rng)
    lo, hi = cop.pit_bounds(y, Q, TAUS)
    assert np.mean(hi > lo) > 0.1  # the test exercises the flat parts
    u = cop.pit(lo, hi, "random", np.random.default_rng(3))
    assert stats.kstest(u, "uniform").pvalue > 0.01
    np.testing.assert_allclose(cop.expected_below(lo, hi, TAUS).mean(axis=0), TAUS, atol=0.015)


def test_midpoint_pit_is_not_uniform_where_mass_sits_on_flat_parts():
    rng = np.random.default_rng(4)
    Q, y = _calibrated_draws(8000, rng)
    lo, hi = cop.pit_bounds(y, Q, TAUS)
    u = cop.pit(lo, hi, "mid")
    assert stats.kstest(u, "uniform").pvalue < 1e-6
    np.testing.assert_array_equal(u, (lo + hi) / 2)


def test_random_pit_stays_in_its_interval_and_is_reproducible():
    lo, hi = np.array([0.0, 0.3, 0.99]), np.array([0.05, 0.3, 1.0])
    u1 = cop.pit(lo, hi, "random", np.random.default_rng(5))
    u2 = cop.pit(lo, hi, "random", np.random.default_rng(5))
    np.testing.assert_array_equal(u1, u2)
    assert np.all((lo <= u1) & (u1 <= hi)) and u1[1] == 0.3
    with pytest.raises(ValueError):
        cop.pit(lo, hi, "random")
    with pytest.raises(ValueError):
        cop.pit(lo, hi, "nearest")


def test_expected_below_for_point_and_interval():
    e = cop.expected_below(np.array([0.3, 0.0]), np.array([0.3, 0.2]), [0.1, 0.3, 0.5])
    np.testing.assert_allclose(e, [[0, 1, 1], [0.5, 1, 1]])


def test_normal_scores_are_finite_at_the_ends():
    z = cop.normal_scores([0.0, 0.5, 1.0], 1e-6)
    assert np.all(np.isfinite(z)) and z[1] == 0.0
    assert z[0] == pytest.approx(stats.norm.ppf(1e-6))


# ---------------------------------------------------------------- corrected training forecasts
def test_loyo_correction_never_uses_the_folds_own_outcomes():
    rng = np.random.default_rng(6)
    n = 600
    Q = _forecasts(n, rng)
    y = rng.uniform(0, 0.2, n)
    folds = np.repeat([2019, 2020, 2021], n // 3)
    a = cop.loyo_corrected(y, Q, folds, TAUS, "log", 1e-4)
    y2 = y.copy()
    y2[folds == 2019] *= 5  # change only 2019's outcomes
    b = cop.loyo_corrected(y2, Q, folds, TAUS, "log", 1e-4)
    np.testing.assert_array_equal(a[folds == 2019], b[folds == 2019])
    assert not np.allclose(a[folds == 2020], b[folds == 2020])
    with pytest.raises(ValueError):
        cop.loyo_corrected(y, Q, np.zeros(n), TAUS, "log", 1e-4)


def _synthetic_oof(n=800, seed=7):
    rng = np.random.default_rng(seed)
    Q = _forecasts(n, rng)
    model = load_copula().base_model
    df = pd.DataFrame(Q, columns=cop.qcols(model, TAUS))
    df.insert(0, "fold", np.repeat([2019, 2020, 2021, 2022], n // 4))
    df.insert(0, "peak_frac", rng.uniform(0, 0.15, n))
    df.insert(0, "issue_time", pd.Timestamp("2020-01-01", tz="UTC"))
    df.insert(0, "fips", "34001")
    df.insert(0, "storm_id", [f"s{i // 4}" for i in range(n)])
    y, Qn = df["peak_frac"].to_numpy(), df[cop.qcols(model, TAUS)].to_numpy()
    c = cp.shifts(y, Qn, TAUS, "log", 1e-4)
    shifts = pd.DataFrame({"model": model, "scale": "log", "tau": TAUS, "shift": c, "chosen": True})
    return df, shifts


def test_training_pits_end_to_end_on_synthetic_files():
    oof, shifts = _synthetic_oof()
    pits = cop.training_pits(oof, shifts)
    cfg = load_copula()
    assert len(pits) == len(oof)
    assert {"lo", "hi", "fold", *cop.qcols(cfg.marginal, TAUS)} <= set(pits.columns)
    assert np.all(pits["lo"] <= pits["hi"])
    check = cop.pit_check(pits, TAUS)
    assert list(check["fold"]) == ["2019", "2020", "2021", "2022", "all"]
    assert check.loc[check["fold"] == "all", "n_rows"].item() == len(oof)


def test_training_pits_refuses_shifts_from_another_run():
    oof, shifts = _synthetic_oof()
    bad = shifts.assign(shift=shifts["shift"] + 0.01)
    with pytest.raises(RuntimeError, match="do not match"):
        cop.training_pits(oof, bad)
    with pytest.raises(RuntimeError, match="chosen"):
        cop.training_pits(oof, shifts.assign(chosen=False))
    with pytest.raises(KeyError):
        cop.training_pits(oof.drop(columns=cop.qcols(load_copula().base_model, TAUS)[:1]), shifts)


# ---------------------------------------------------------------- config
def test_copula_config_loads_and_keeps_the_independence_ablation():
    cfg = load_copula()
    assert cfg.marginal == "lgbmq_full_log_qavg_cp" and cfg.base_model == "lgbmq_full_log_qavg"
    assert "independent" in cfg.structures and cfg.structures[0] == "independent"
    assert list(load_lgbm_quantile().quantiles) == TAUS
    raw = cfg.model_dump()
    with pytest.raises(ValueError, match="independence"):
        CopulaCfg(**{**raw, "structures": ["exchangeable", "exp_decay"]})
    with pytest.raises(ValueError, match="order of simplicity"):
        CopulaCfg(**{**raw, "structures": ["independent", "blend", "exp_decay"]})
    with pytest.raises(ValueError, match="conformal-corrected"):
        CopulaCfg(**{**raw, "marginal": "lgbmq_full_log_qavg"})
