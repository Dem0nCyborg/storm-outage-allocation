"""CRPS, calibration and the loss bootstrap (Phase 3). The roadmap's required check: the CRPS of a
point forecast equals its absolute error."""

import numpy as np
import pytest
from scipy import stats

from outage.evaluation import bootstrap as bs
from outage.evaluation import calibration as cal
from outage.evaluation import crps

TAUS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
RNG = np.random.default_rng(535)


def _normal_crps(y, mu=0.0, sigma=1.0):
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


# --------------------------------------------------------------------------- point identity
def test_point_forecast_crps_equals_absolute_error():
    y = RNG.random(500)
    p = RNG.random(500)
    Q = np.repeat(p[:, None], len(TAUS), axis=1)  # all quantiles at the point forecast
    assert crps.crps_quantiles(y, Q, TAUS) == pytest.approx(np.abs(y - p), abs=1e-12)
    for yi, pi in zip(y[:20], p[:20], strict=True):
        assert crps.crps_samples([pi] * 7, yi) == pytest.approx(abs(yi - pi), abs=1e-12)


# --------------------------------------------------------------------------- against closed form
def test_quantile_crps_matches_the_normal_closed_form():
    taus = np.linspace(0.005, 0.995, 199)
    y = np.array([-2.0, -0.3, 0.0, 0.7, 2.5])
    Q = np.repeat(stats.norm.ppf(taus)[None, :], len(y), axis=0)
    got = crps.crps_quantiles(y, Q, taus, grid_size=4000)
    assert got == pytest.approx(_normal_crps(y), rel=0.02)


def test_sample_crps_matches_the_normal_closed_form():
    s = stats.norm.ppf((np.arange(20000) + 0.5) / 20000)  # an evenly spread "sample"
    for y in (-1.5, 0.2, 2.0):
        assert crps.crps_samples(s, y) == pytest.approx(_normal_crps(y), rel=1e-3)


def test_sample_crps_matches_the_brute_force_formula():
    s = RNG.random(60)
    y = 0.37
    brute = np.abs(s - y).mean() - np.abs(s[:, None] - s[None, :]).mean() / 2
    assert crps.crps_samples(s, y) == pytest.approx(brute, abs=1e-12)


def test_grouped_sample_crps_matches_one_by_one():
    pools = {"a": RNG.random(30), "b": RNG.random(5) * 3}
    group = np.array(["a", "b", "a", "b", "b"])
    y = RNG.random(5)
    got = crps.crps_sample_groups(y, group, pools)
    want = [crps.crps_samples(pools[g], v) for g, v in zip(group, y, strict=True)]
    assert got == pytest.approx(want, abs=1e-12)


# --------------------------------------------------------------------------- properties
def test_sharper_correct_forecast_scores_better():
    y = np.zeros(1)
    wide = stats.norm.ppf(TAUS)[None, :] * 2
    narrow = stats.norm.ppf(TAUS)[None, :] * 0.5
    assert crps.crps_quantiles(y, narrow, TAUS)[0] < crps.crps_quantiles(y, wide, TAUS)[0]


def test_crossed_quantiles_are_sorted_before_scoring():
    Q = np.array([[0.3, 0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]])
    assert crps.crps_quantiles([0.25], Q, TAUS) == pytest.approx(
        crps.crps_quantiles([0.25], np.sort(Q, axis=1), TAUS)
    )


def test_bad_shapes_and_levels_are_rejected():
    with pytest.raises(ValueError):
        crps.crps_quantiles([0.1, 0.2], np.zeros((3, 8)), TAUS)
    with pytest.raises(ValueError):
        crps.crps_quantiles([0.1], np.zeros((1, 2)), [0.5, 0.5])
    with pytest.raises(ValueError):
        crps.crps_quantiles([0.1], np.zeros((1, 2)), [0.0, 0.5])


def test_pinball():
    assert crps.pinball([1.0], [0.0], 0.9)[0] == pytest.approx(0.9)
    assert crps.pinball([0.0], [1.0], 0.9)[0] == pytest.approx(0.1)


# --------------------------------------------------------------------------- calibration
def test_calibrated_forecast_has_nominal_coverage():
    n = 40000
    y = RNG.normal(size=n)
    Q = np.repeat(stats.norm.ppf(TAUS)[None, :], n, axis=0)
    qc = cal.quantile_coverage(y, Q, TAUS)
    assert qc["error"].abs().max() < 0.01
    ic = cal.interval_coverage(y, Q, TAUS)
    assert list(ic["nominal"]) == [0.5, 0.8, 0.9]  # 95/99% need 2.5%/0.5% quantiles
    assert (ic["error"].abs() < 0.01).all()


def test_too_narrow_forecast_undercovers():
    n = 20000
    y = RNG.normal(size=n)
    Q = np.repeat(stats.norm.ppf(TAUS)[None, :] * 0.5, n, axis=0)
    ic = cal.interval_coverage(y, Q, TAUS)
    assert (ic["error"] < -0.1).all()
    assert cal.calibration_error(y, Q, TAUS) > 0.05


# --------------------------------------------------------------------------- loss bootstrap
def test_loss_bootstrap_detects_a_better_forecast_and_pairs_resamples():
    sid = np.repeat([f"s{i}" for i in range(80)], 6)
    y = RNG.lognormal(-4, 1, len(sid))
    good = np.abs(RNG.normal(0, 0.1, len(y))) * y
    bad = np.abs(y - np.median(y))
    models, diffs = bs.bootstrap_losses(
        sid, y, {"good": good, "bad": bad, "same": bad.copy()}, [("good", "bad"), ("same", "bad")],
        n_resamples=300,
    )  # fmt: skip
    assert set(diffs["metric"]) == {"crps", "crps_top_decile"}
    assert (diffs.query("model == 'good'")["verdict"] == "model better").all()
    same = diffs.query("model == 'same'")
    assert (same[["diff", "lo", "hi"]] == 0).all().all()
    est = models.query("model == 'bad' and metric == 'crps'")["estimate"].iloc[0]
    assert est == pytest.approx(bad.mean())
