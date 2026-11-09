"""Conformal recalibration: the coverage guarantee, the two scales, the year folds, the
out-of-fold refit never seeing its own year, and the coverage bootstrap."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.stats import norm

from outage.config import LgbmQuantileCfg, load_lgbm_quantile
from outage.evaluation import calibration as cal
from outage.evaluation import conformal as cp

TAUS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


SD = 0.05  # outcome noise, in fractions of customers: everything stays inside [0, 1]


def _overconfident(n, rng, spread=0.5):
    """y ~ N(m, SD^2) per row; the forecast claims N(m, (spread SD)^2): far too narrow."""
    m = rng.uniform(0.3, 0.7, n)
    y = m + rng.normal(0, SD, n)
    Q = m[:, None] + spread * SD * norm.ppf(TAUS)[None, :]
    return y, Q


# --------------------------------------------------------------------------- shifts
def test_conformal_shift_restores_coverage_on_new_rows():
    rng = np.random.default_rng(0)
    y_cal, Q_cal = _overconfident(4000, rng)
    y_new, Q_new = _overconfident(20000, rng)
    before = cal.quantile_coverage(y_new, Q_new, TAUS)["share_below"].to_numpy()
    assert before[-1] < 0.95 and before[0] > 0.15  # badly overconfident to start with
    c = cp.shifts(y_cal, Q_cal, TAUS, "raw", eps=0)
    after = cal.quantile_coverage(y_new, cp.apply_shifts(Q_new, c, "raw", eps=0), TAUS)
    assert after["share_below"].to_numpy() == pytest.approx(TAUS, abs=0.015)


def test_finite_sample_guarantee_on_the_calibration_rows_themselves():
    """Shifting to the ceil(tau (n+1))-th smallest score puts exactly that many of the n
    calibration rows at or below q' (continuous scores, no ties) -- never fewer than tau n."""
    rng = np.random.default_rng(1)
    for n in (19, 50, 333):
        y, Q = _overconfident(n, rng)
        c = cp.shifts(y, Q, TAUS, "raw", eps=0)
        share = (y[:, None] <= Q + c[None, :]).mean(axis=0)
        k = np.minimum(np.ceil(np.asarray(TAUS) * (n + 1)), n)
        assert share == pytest.approx(k / n)
        assert (share >= np.asarray(TAUS)).all()


def test_a_calibrated_forecast_is_left_almost_unchanged():
    rng = np.random.default_rng(2)
    y, Q = _overconfident(20000, rng, spread=1.0)
    assert np.abs(cp.shifts(y, Q, TAUS, "raw", eps=0)).max() < 0.05 * SD


def test_log_scale_shift_multiplies_and_raw_scale_adds():
    Q = np.array([[0.01, 0.02], [0.1, 0.2]])
    up = cp.apply_shifts(Q, [np.log(2), np.log(2)], "log", eps=0)
    assert up == pytest.approx(2 * Q)
    assert cp.apply_shifts(Q, [0.05, 0.05], "raw") == pytest.approx(Q + 0.05)
    # results stay valid fractions and ordered, even when a shift would cross levels
    out = cp.apply_shifts(Q, [0.5, -0.5], "raw")
    assert out.min() >= 0 and out.max() <= 1 and (np.diff(out, axis=1) >= 0).all()


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="scale"):
        cp.shifts(np.ones(3), np.ones((3, 2)), [0.1, 0.9], "sqrt")
    with pytest.raises(ValueError, match="n_rows"):
        cp.shifts(np.ones(3), np.ones((3, 3)), [0.1, 0.9], "raw")
    with pytest.raises(ValueError, match="two folds"):
        cp.choose_scale(np.ones(3), np.ones((3, 2)), [0.1, 0.9], [1, 1, 1])
    d = load_lgbm_quantile().model_dump()
    for bad in ({"scales": []}, {"scales": ["raw", "raw"]}, {"scales": ["sqrt"]}):
        with pytest.raises(ValidationError):
            LgbmQuantileCfg(**(d | {"conformal": bad}))
    assert LgbmQuantileCfg(**(d | {"conformal": None})).conformal is None


# --------------------------------------------------------------------------- scale choice
def test_choose_scale_prefers_log_when_errors_are_multiplicative():
    """Outages vary by a factor, not by a fixed fraction: a log-scale shift should win."""
    rng = np.random.default_rng(3)
    n = 6000
    med = np.exp(rng.uniform(np.log(1e-3), np.log(0.3), n))
    y = np.clip(med * np.exp(rng.normal(0, 1.0, n)), 0, 1)
    Q = np.clip(med[:, None] * np.exp(0.4 * norm.ppf(TAUS))[None, :], 0, 1)  # too narrow
    folds = np.repeat([2019, 2020, 2021, 2022], n // 4)
    best, table = cp.choose_scale(y, Q, TAUS, folds, eps=1e-4)
    assert best == "log"
    t = table.set_index("scale")
    assert t.loc["log", "calibration_error"] < t.loc["none", "calibration_error"] / 3
    assert t["chosen"].sum() == 1 and t.loc["log", "chosen"]


# --------------------------------------------------------------------------- folds
def test_year_folds_clip_strays_into_the_configured_years():
    t = pd.Series(
        pd.to_datetime(
            ["2018-12-31 05:30", "2019-06-01 00:00", "2022-12-31 23:00", "2023-01-02 00:00"]
        )
    )
    assert cp.year_folds(t, [2019, 2020, 2021, 2022]).tolist() == [2019, 2019, 2022, 2022]


def test_out_of_fold_predictions_never_see_their_own_year():
    """Each year's target is a constant far from the others and no feature reveals the year:
    a model that trained on the held-out year would predict its constant; one that did not
    can only predict the other years' values."""
    from outage.models import quantile as qm
    from outage.models.lgbm_point import Transform

    years = np.repeat([2019, 2020, 2021, 2022], 100)
    level = {2019: 0.1, 2020: 0.2, 2021: 0.3, 2022: 0.9}
    z = np.array([level[y] for y in years])
    X = pd.DataFrame({"noise": np.random.default_rng(4).normal(size=len(z))})
    d = load_lgbm_quantile().model_dump()
    d.update(quantiles=[0.1, 0.5, 0.9], seeds=[1], ensemble=None)
    cfg = LgbmQuantileCfg(**d)
    rounds = {t: 50 for t in cfg.quantiles}
    params = {"num_leaves": 4, "min_child_samples": 5}
    Q = qm.oof_quantiles(X, z, years, cfg, params, rounds, Transform("raw"), seed=1)
    held_2022 = Q[years == 2022]
    assert held_2022.max() < 0.5  # never saw 0.9: all mass on the 0.1-0.3 years
    assert (np.diff(Q, axis=1) >= 0).all()


# --------------------------------------------------------------------------- coverage CI
def test_coverage_bootstrap_flags_overconfidence_and_accepts_calibration():
    rng = np.random.default_rng(5)
    storms = np.repeat(np.arange(400), 10)
    m = rng.uniform(-2, 2, len(storms))
    y = m + rng.normal(0, 1, 400)[storms] * 0.3 + rng.normal(0, 0.95, len(storms))
    sd = np.sqrt(0.3**2 + 0.95**2)
    good = m[:, None] + sd * norm.ppf(TAUS)[None, :]
    narrow = m[:, None] + 0.5 * sd * norm.ppf(TAUS)[None, :]
    ok = cal.coverage_bootstrap(storms, y, good, TAUS, n_resamples=300).set_index("metric")
    bad = cal.coverage_bootstrap(storms, y, narrow, TAUS, n_resamples=300).set_index("metric")
    assert set(ok.index) == {"cover_50", "cover_80", "cover_90", "below_q95", "below_q99"}
    assert (ok["verdict"] == "consistent").all()
    assert (bad.loc[["cover_50", "cover_80", "cover_90", "below_q95"], "verdict"]
            == "below nominal").all()  # fmt: skip
    assert ((ok["lo"] <= ok["value"]) & (ok["value"] <= ok["hi"])).all()
