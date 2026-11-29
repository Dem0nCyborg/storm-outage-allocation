"""Decision inputs (restoration curves) and the regret summaries."""

import numpy as np
import pandas as pd
import pytest

from outage.config import PREPOSITIONED_ONLY, RECOURSE_ONLY, load_decision
from outage.decision import inputs as I
from outage.evaluation import regret as rg


class _StubModel:
    """Restoration 'model' with mean hours 5 + 10 log10(peak / 1%) (log-linear in the peak)."""

    def predict(self, frame):
        p = frame["peak_frac"].to_numpy()
        mean = 5 + 10 * np.log10(p / 0.01) + frame["k"].to_numpy()
        return mean / 2, mean


def test_restoration_curves_interpolate_exactly_for_log_linear_hours():
    frame = pd.DataFrame({"peak_frac": [0.05, 0.2, 0.5], "k": [0.0, 1.0, 2.0]}, index=[7, 7, 9])
    g = 11
    curves = I.restoration_curves(_StubModel(), frame, g, chunk=7)
    peaks = np.array([[0.003, 0.013, 0.77], [1.0, 0.0101, 0.4]])
    got = I.hours_at(curves, peaks, g)
    p = np.clip(peaks, 0.01, 1)
    expected = 5 + 10 * np.log10(p / 0.01) + np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    np.testing.assert_allclose(
        I.hours_at(curves, np.array([0.5, 0.5, 0.5]), g),
        expected[1] * 0 + 5 + 10 * np.log10(50) + [0, 1, 2],
    )


def test_settings_matrix_size():
    cfg = load_decision()
    s = rg.settings(cfg)
    n_main = 2 * len(cfg.elasticity_sweep) * len(cfg.budget_shares)
    assert sum(x.run == "main" for x in s) == n_main
    assert len({x for x in s}) == len(s)
    sens = [x for x in s if x.run != "main"]
    assert all(x.elasticity == cfg.elasticity_main for x in sens)
    assert all(x.restoration == cfg.restoration_model for x in sens)


def _fake_regret(n_storms=60, seed=0):
    rng = np.random.default_rng(seed)
    cfg = load_decision()
    rows = []
    for i in range(n_storms):
        oracle = rng.lognormal(10, 1)
        base = rng.uniform(0.05, 0.5)
        for mode in rg.MODES:
            for pol in cfg.policies:
                if pol in (RECOURSE_ONLY if mode == "prepositioned" else PREPOSITIONED_ONLY):
                    continue
                factor = {
                    "population": 2.0,
                    "point_lgbm": 1.0,
                    "point_median": 1.0,
                    "dist_independent": 0.5,
                    "dist_copula": 0.5,
                    "dist_exact": 0.5,
                    "wait_and_see": 0.7,
                }[pol]
                r = base * factor * oracle
                rows.append(
                    {
                        "run": "main",
                        "elasticity": 0.6,
                        "budget_kind": "share",
                        "budget": 1.0,
                        "restoration": "cox_ph",
                        "lambda_mult": 1.0,
                        "delta": 0.5,
                        "truth": "model",
                        "mode": mode,
                        "policy": pol,
                        "storm_id": f"s{i:03d}",
                        "n_counties": int(rng.integers(2, 80)),
                        "storm_type": "x",
                        "total_out": rng.lognormal(8, 1),
                        "budget_crews": 10.0,
                        "damage": oracle + r,
                        "oracle_damage": oracle,
                        "regret": r,
                        "regret_raw": r,
                        "regret_pct": 100 * r / oracle,
                        "reserve_share": 0.0,
                        "converged": True,
                    }
                )
    return pd.DataFrame(rows)


def test_bootstrap_verdicts():
    reg = _fake_regret()
    b = rg.bootstrap_regret(reg, n_resamples=300)
    pre = b[b["model"].str.endswith("|prepositioned")]
    v = pre.set_index(["model", "reference"])["verdict"]
    assert v[("point_lgbm|prepositioned", "population|prepositioned")] == "model better"
    assert v[("point_median|prepositioned", "point_lgbm|prepositioned")] == "no clear difference"
    assert v[("dist_copula|prepositioned", "point_median|prepositioned")] == "model better"
    same = b[
        (b["model"] == "dist_copula|recourse") & (b["reference"] == "dist_copula|prepositioned")
    ]
    assert same["diff_pp"].abs().max() == 0 and (same["wilcoxon_p"] == 1).all()
    names = set(b["model"]) | set(b["reference"])
    assert "wait_and_see|prepositioned" not in names and "dist_exact|recourse" not in names
    w = b[(b["model"] == "dist_copula|recourse") & (b["reference"] == "wait_and_see|recourse")]
    assert w["verdict"].item() == "model better"
    r = rg.robustness(b)
    assert r.set_index(["model", "reference"]).loc[
        ("dist_copula|prepositioned", "point_median|prepositioned"), "robust"
    ]


def test_summary_total_is_ratio_of_sums():
    reg = _fake_regret(20)
    s = rg.summary_table(reg)
    x = reg[(reg["mode"] == "prepositioned") & (reg["policy"] == "population")]
    got = s[(s["mode"] == "prepositioned") & (s["policy"] == "population")]
    assert got["total_regret_pct"].item() == pytest.approx(
        100 * x["regret"].sum() / x["oracle_damage"].sum()
    )
    assert got["n_storms"].item() == 20


def test_size_groups():
    g = rg.size_group(np.array([2, 10, 11, 50, 51, 138]), [2, 11, 51])
    assert list(g) == ["2-10", "2-10", "11-50", "11-50", "51+", "51+"]


def test_exact_percentile_peaks_average_matches_many_draws():
    """dist_exact's quadrature is the limit of the scenario average (same marginal)."""
    from outage.models.copula import quantile_values

    taus = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    Q = np.array(
        [
            [0.001, 0.002, 0.005, 0.01, 0.03, 0.08, 0.12, 0.3],
            [0.0, 0.0, 0.001, 0.004, 0.01, 0.02, 0.05, 0.09],
        ]
    )
    X = I.exact_percentile_peaks(Q, taus, 4000)
    U = np.random.default_rng(0).uniform(size=(400_000, 2))
    mc = quantile_values(Q, taus, U)
    np.testing.assert_allclose(X.mean(axis=0), mc.mean(axis=0), rtol=5e-3)
    np.testing.assert_allclose((X**1.6).mean(axis=0), (mc**1.6).mean(axis=0), rtol=1e-2)
