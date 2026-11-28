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


# ================================================================ step 2: correlation structures
def _grid_counties(n_side=6, spacing_deg=0.5):
    lat, lon = np.meshgrid(
        40 + spacing_deg * np.arange(n_side), -78 + spacing_deg * np.arange(n_side)
    )
    return lat.ravel(), lon.ravel()


def _synthetic_blocks(R, n_storms=400, sizes=(3, 12), draws=1, seed=11, n_years=4):
    """Storms hitting random subsets of counties, scores ~ N(0, R[subset])."""
    rng = np.random.default_rng(seed)
    n = len(R)
    storms, years, idx, zs = [], [], [], []
    for s in range(n_storms):
        k = rng.integers(sizes[0], sizes[1] + 1)
        ii = np.sort(rng.choice(n, size=k, replace=False))
        L = np.linalg.cholesky(R[np.ix_(ii, ii)])
        zs.append(L @ rng.standard_normal((k, draws)))
        storms.append(f"s{s:04d}")
        years.append(2019 + s % n_years)
        idx.append(ii)
    return cop.Blocks(storms, np.asarray(years), idx, zs)


def test_distance_matrix_known_values():
    # New York City to Philadelphia: about 130 km
    D = cop.distance_matrix([40.7128, 39.9526], [-74.0060, -75.1652])
    assert D[0, 1] == pytest.approx(130, abs=3)
    assert D[0, 0] == 0 and D[0, 1] == D[1, 0]


def test_structured_models_are_valid_correlation_matrices():
    lat, lon = _grid_counties()
    D = cop.distance_matrix(lat, lon)
    rng = np.random.default_rng(12)
    for kind in ("exchangeable", "exp_decay", "exp_decay_floor"):
        for _ in range(5):
            p = cop._unpack(kind, rng.normal(0, 2, 3))
            R = cop.structured_corr(D, kind, p)
            assert np.allclose(np.diag(R), 1) and np.allclose(R, R.T)
            assert np.linalg.eigvalsh(R)[0] > 0
    p = cop._unpack("exp_decay_floor", [5.0, 5.0, 0.0])
    assert p["sill"] + p["floor"] < 1
    assert np.array_equal(cop.structured_corr(D, "independent", {}), np.eye(len(D)))
    with pytest.raises(ValueError):
        cop.structured_corr(D, "blend", {})


def test_loglik_is_zero_under_independence_and_prefers_the_true_matrix():
    lat, lon = _grid_counties()
    D = cop.distance_matrix(lat, lon)
    R = cop.structured_corr(D, "exp_decay", {"sill": 0.6, "length_km": 80})
    b = _synthetic_blocks(R)
    assert cop.loglik(b, np.eye(len(D))) == pytest.approx(0, abs=1e-9)
    assert cop.loglik(b, R) > 20
    bad = np.full_like(R, 0.99)
    np.fill_diagonal(bad, 1)
    bad[0, 1] = bad[1, 0] = -0.99  # not positive definite
    b0 = cop.Blocks(["x"], np.array([2019]), [np.array([0, 1, 2])], [np.zeros((3, 1))])
    assert cop.loglik(b0, bad) == -np.inf


def test_fitting_independent_data_recovers_the_identity():
    """Roadmap 8.3: a copula fitted on independent data must give Sigma ~ I."""
    lat, lon = _grid_counties()
    D = cop.distance_matrix(lat, lon)
    b = _synthetic_blocks(np.eye(len(D)), n_storms=300, draws=4)
    p, ll = cop.fit_structured(b, D, "exchangeable")
    assert p["rho"] < 0.03 and ll < 3
    p, _ = cop.fit_structured(b, D, "exp_decay")
    R = cop.structured_corr(D, "exp_decay", p)
    off = R[~np.eye(len(D), dtype=bool)]
    assert np.abs(off).max() < 0.1
    r, N = cop.pairwise_corr(b, len(D))
    m = N >= 5
    np.fill_diagonal(m, False)
    assert m.sum() > 100 and abs(r[m].mean()) < 0.03  # no bias: noise around zero


def test_fitting_recovers_known_decay_parameters():
    lat, lon = _grid_counties(n_side=7)
    D = cop.distance_matrix(lat, lon)
    true = {"sill": 0.5, "length_km": 90.0}
    b = _synthetic_blocks(cop.structured_corr(D, "exp_decay", true), n_storms=250, draws=6)
    p, _ = cop.fit_structured(b, D, "exp_decay")
    assert p["sill"] == pytest.approx(true["sill"], abs=0.08)
    assert p["length_km"] == pytest.approx(true["length_km"], rel=0.3)
    pf, llf = cop.fit_structured(b, D, "exp_decay_floor")
    assert pf["floor"] < 0.1  # no floor in the truth
    pe, lle = cop.fit_structured(b, D, "exchangeable")
    assert lle < llf


def test_pairwise_corr_matches_complete_data_and_counts_shared_storms():
    rng = np.random.default_rng(13)
    Z = rng.multivariate_normal([0, 0, 0], [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]], size=3000)
    b = cop.Blocks([f"s{i}" for i in range(3000)], np.zeros(3000), [np.arange(3)] * 3000,
                   [z[:, None] for z in Z])  # fmt: skip
    r, N = cop.pairwise_corr(b, 4)  # county 3 is never hit
    assert r[0, 1] == pytest.approx(0.5, abs=0.05) and abs(r[0, 2]) < 0.06
    assert N[0, 1] == 3000 and N[0, 3] == 0 and r[0, 3] == 0 and r[3, 3] == 1


def test_nearest_correlation_repairs_an_invalid_matrix_and_keeps_a_valid_one():
    A = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1.0]])
    assert np.linalg.eigvalsh(A)[0] < 0
    R = cop.nearest_correlation(A, 1e-4)
    assert np.allclose(np.diag(R), 1) and np.linalg.eigvalsh(R)[0] > 0
    assert np.allclose(cop.nearest_correlation(R, 1e-4), R, atol=1e-8)
    np.linalg.cholesky(R)
    lat, lon = _grid_counties()
    S = cop.structured_corr(
        cop.distance_matrix(lat, lon), "exp_decay", {"sill": 0.5, "length_km": 50}
    )
    assert np.array_equal(cop.nearest_correlation(S, 1e-4), S)


def test_blend_moves_from_the_structured_model_to_the_pair_estimates():
    S = np.array([[1, 0.2, 0.2], [0.2, 1, 0.2], [0.2, 0.2, 1.0]])
    r = np.array([[1, 0.6, 0.0], [0.6, 1, 0.0], [0.0, 0.0, 1.0]])
    N = np.full((3, 3), 50.0)
    assert np.allclose(cop.blend_corr(S, r, N, np.inf, 1e-4), S)
    B = cop.blend_corr(S, r, N, 50.0, 1e-4)  # weight 1/2
    assert B[0, 1] == pytest.approx(0.4, abs=1e-6) and B[0, 2] == pytest.approx(0.1, abs=1e-6)
    B0 = cop.blend_corr(S, r, np.zeros((3, 3)), 1.0, 1e-4)  # pairs never met: structured
    assert np.allclose(B0, S)


def test_storm_blocks_groups_rows_and_checks_counties():
    df = pd.DataFrame({"storm_id": ["b", "a", "b", "a"], "fips": ["2", "1", "1", "3"],
                       "fold": [2020, 2019, 2020, 2019]})  # fmt: skip
    Z = np.arange(8.0).reshape(4, 2)
    b = cop.storm_blocks(df, Z, ["1", "2", "3"])
    assert b.storm == ["a", "b"] and list(b.year) == [2019, 2020]
    assert list(b.idx[0]) == [0, 2] and np.array_equal(b.Z[0], Z[[1, 3]])
    assert b.n_multi == 2 and b.subset([True, False]).storm == ["a"]
    with pytest.raises(KeyError):
        cop.storm_blocks(df, Z, ["1", "2"])
    with pytest.raises(ValueError, match="twice"):
        cop.storm_blocks(df.assign(fips=["1", "1", "1", "3"]), Z, ["1", "2", "3"])


def test_score_draws_shapes_and_reproducibility():
    lo, hi = np.array([0.0, 0.4, 0.99]), np.array([0.05, 0.4, 1.0])
    a = cop.score_draws(lo, hi, "random", 20, 1e-6, 1)
    assert a.shape == (3, 20) and np.array_equal(a, cop.score_draws(lo, hi, "random", 20, 1e-6, 1))
    assert np.allclose(a[1], stats.norm.ppf(0.4)) and np.all(a[0] <= stats.norm.ppf(0.05))
    m = cop.score_draws(lo, hi, "mid", 20, 1e-6, 1)
    assert m.shape == (3, 1) and m[0, 0] == pytest.approx(stats.norm.ppf(0.025))


def test_corr_by_distance_counts_every_pair_once():
    lat, lon = _grid_counties()
    D = cop.distance_matrix(lat, lon)
    b = _synthetic_blocks(np.eye(len(D)), n_storms=50)
    c = cop.corr_by_distance(b, D, [0, 50, 100, 5000])
    assert c["n_pairs"].sum() == sum(len(i) * (len(i) - 1) // 2 for i in b.idx)


def test_loyo_fits_never_see_the_held_out_year(monkeypatch):
    lat, lon = _grid_counties()
    D = cop.distance_matrix(lat, lon)
    b = _synthetic_blocks(cop.structured_corr(D, "exp_decay", {"sill": 0.5, "length_km": 80}),
                          n_storms=120)  # fmt: skip
    seen = []
    real = cop.fit_structured

    def spy(blocks, D, kind):
        seen.append(set(blocks.year))
        return real(blocks, D, kind)

    monkeypatch.setattr(cop, "fit_structured", spy)
    monkeypatch.setattr(cop, "pairwise_corr", lambda bl, n: (seen.append(set(bl.year)),
                        np.eye(n), np.zeros((n, n)))[1:])  # fmt: skip
    loyo, kappa = cop.loyo_scores(b, D, ["independent", "exp_decay", "blend"], "exp_decay",
                                  [10.0], 1e-4)  # fmt: skip
    years = sorted(set(b.year))
    # per held-out year: the independent and exp_decay fits, then the blend's pair estimates
    # (the blend reuses the exp_decay fit as its base)
    assert len(seen) == 3 * len(years)
    for k, f in enumerate(years):
        assert all(s == set(years) - {f} for s in seen[3 * k : 3 * k + 3])
    assert set(loyo["fold"]) == {str(y) for y in years}
    assert set(kappa["kappa"]) == {10.0, np.inf}


def test_fit_copula_returns_every_configured_structure():
    lat, lon = _grid_counties(n_side=5)
    D = cop.distance_matrix(lat, lon)
    b = _synthetic_blocks(cop.structured_corr(D, "exp_decay", {"sill": 0.5, "length_km": 80}),
                          n_storms=80, draws=3)  # fmt: skip
    cfg = load_copula()
    fit = cop.fit_copula(b, D, [str(i) for i in range(len(D))], cfg)
    assert set(fit.R) == set(cfg.structures)
    assert list(fit.params["structure"]) == list(cfg.structures)
    assert np.array_equal(fit.R["independent"], np.eye(len(D)))
    for R in fit.R.values():
        np.linalg.cholesky(R)
    gain = fit.params.set_index("structure")["loyo_loglik_per_storm"]
    assert gain["exp_decay"] > gain["exchangeable"] > 0 == gain["independent"]
    assert fit.params.loc[fit.params.structure == "blend", "kappa"].item() in [
        *cfg.fit.kappa_grid,
        np.inf,
    ]
