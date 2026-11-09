"""Quantile LightGBM: crossing fix, climatology distribution, end-to-end on a synthetic panel
whose outages are driven by gust (so the full model must beat county history)."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from outage import paths
from outage.config import LgbmQuantileCfg, load_lgbm_quantile
from outage.evaluation.crps import crps_samples
from outage.models import quantile as qm
from outage.models.lgbm_point import Transform


def _cfg(**over):
    d = load_lgbm_quantile().model_dump()
    d.update(max_rounds=200, early_stopping_rounds=20, quantiles=[0.1, 0.5, 0.9])
    d.update(seeds=[535], ensemble=None)  # one seed unless a test asks for the ensemble
    d["fixed"] = {**d["fixed"], "learning_rate": 0.1}
    d.update(over)
    return LgbmQuantileCfg(**d)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A gust-driven panel plus the Phase 2 files the quantile run reads."""
    from test_lgbm_point import _panel

    from outage.evaluation.splits import time_split
    from outage.models.naive import fit_predict

    p = _panel(storms_per_year=40, counties=10)
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    pd.DataFrame(
        [{"feature_set": f, "transform": t, "num_leaves": 7, "min_child_samples": 10}
         for f in ("full", "pre_storm") for t in ("raw", "log")]
    ).to_parquet(tmp_path / "lgbm_point_val.parquet")  # fmt: skip
    val = p.iloc[time_split(p).val]
    ev, preds, _ = fit_predict(p)
    point = val[["storm_id", "fips", "issue_time", "peak_frac"]].reset_index(drop=True)
    point = point.assign(**preds, lgbm_full_raw=np.median(val["peak_frac"]))
    point.to_parquet(tmp_path / "predictions_val.parquet")
    return p


# --------------------------------------------------------------------------- pieces
def test_crossed_quantiles_are_sorted_and_counted():
    class Fake:
        best_iteration_ = 1

        def __init__(self, v):
            self.v = np.asarray(v, dtype=float)

        def predict(self, X, num_iteration=None):
            return self.v

    models = {0.1: Fake([0.1, 0.3]), 0.5: Fake([0.2, 0.1]), 0.9: Fake([0.3, 0.5])}
    Q, crossed = qm.predict_quantiles(models, None, Transform("raw"))
    assert crossed == 0.5  # the second row had q0.5 < q0.1
    assert (np.diff(Q, axis=1) >= 0).all()


def test_climatology_dist_uses_county_then_state_history():
    train = pd.DataFrame(
        {
            "fips": ["34001"] * 5 + ["34003"] * 2,
            "state_fips": ["34"] * 7,
            "peak_frac": [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.9],
        }
    )
    ev = pd.DataFrame(
        {"fips": ["34001", "34003"], "state_fips": ["34", "34"], "peak_frac": [0.25, 0.0]}
    )
    crps, Q = qm.climatology_dist(train, ev, "peak_frac", [0.1, 0.5, 0.9], min_storms=5)
    assert crps[0] == pytest.approx(crps_samples([0.1, 0.2, 0.3, 0.4, 0.5], 0.25))
    assert crps[1] == pytest.approx(crps_samples(train["peak_frac"], 0.0))  # state pool
    assert Q[0, 1] == pytest.approx(0.3)


def test_config_rejects_bad_levels_and_duplicate_seeds():
    d = load_lgbm_quantile().model_dump()
    for bad in ({"quantiles": [0.5, 0.1]}, {"quantiles": [0.0, 0.5]}, {"seeds": [1, 1]}):
        with pytest.raises(ValidationError):
            LgbmQuantileCfg(**(d | bad))


def test_missing_point_results_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="make train"):
        qm.tree_settings()


# --------------------------------------------------------------------------- end to end
def test_end_to_end_on_a_gust_driven_panel(synthetic):
    cfg = _cfg(conformal=None)
    res = qm.run(synthetic, cfg)
    summary, calib, preds, losses, models = res[:5]
    names = {qm.model_name(f, t) for f in cfg.feature_sets for t in cfg.transforms}
    assert names | {"climatology_dist"} == set(summary["model"])
    assert res.shifts.empty and res.scale_choice.empty  # no conformal step when disabled
    s = summary.set_index("model")
    # outcome is driven by fc_max_gust: the full models must beat county history and pre_storm
    for t in cfg.transforms:
        assert s.loc[f"lgbmq_full_{t}", "crps"] < 0.8 * s.loc["climatology_dist", "crps"]
        assert s.loc[f"lgbmq_full_{t}", "crps"] < 0.8 * s.loc[f"lgbmq_pre_storm_{t}", "crps"]
    # every row's quantiles are ordered, and in [0, 1]
    for n in names:
        Q = preds[[qm.col(n, t) for t in cfg.quantiles]].to_numpy()
        assert (np.diff(Q, axis=1) >= 0).all() and Q.min() >= 0 and Q.max() <= 1
    # point models enter with CRPS = |error|
    assert losses["climatology_mean"] == pytest.approx(
        np.abs(pd.read_parquet(paths.METRICS_DIR / "predictions_val.parquet")["climatology_mean"]
               - preds["peak_frac"]).to_numpy()
    )  # fmt: skip
    assert len(models) == len(names) * len(cfg.seeds)


def test_ensemble_keeps_the_first_seed_and_adds_both_combinations(synthetic):
    one = qm.run(synthetic, _cfg(seeds=[1], conformal=None))
    ens_cfg = _cfg(seeds=[1, 2], conformal={"scales": ["log"]},
                   ensemble={"combine": ["qavg", "mixture"]})  # fmt: skip
    two = qm.run(synthetic, ens_cfg)
    assert len(two.models) == 2 * 4
    c = qm.col("lgbmq_full_raw", 0.5)
    assert np.array_equal(one.predictions[c], two.predictions[c])  # single model = first seed
    s = two.summary.set_index("model")
    for base in ("lgbmq_full_raw", "lgbmq_pre_storm_log"):
        for suffix in ("_qavg", "_mix", "_qavg_cp", "_mix_cp"):
            assert base + suffix in s.index and base + suffix in two.losses
        assert s.loc[base + "_qavg", "seed_spread"] > 0  # the second seed changes the forecast
        assert np.isnan(s.loc[base, "seed_spread"])
        # the ensembles are corrected from their own out-of-fold ensembles
        assert qm.col(base + "_mix", 0.5) in two.oof.columns
        assert (two.shifts["model"] == base + "_mix").any()
    # ensemble columns go to their own (float32) file; the single-model file is unchanged
    single, ens = qm.split_predictions(two.predictions)
    assert not any(qm.is_ensemble(c) for c in single.columns)
    assert set(one.predictions.columns) - {c for c in one.predictions if "_cp@" in c} <= set(
        single.columns
    )
    assert all(qm.is_ensemble(c) for c in ens.columns if "@" in c)
    assert {d.name for c, d in ens.dtypes.items() if "@" in c} == {"float32"}
    assert qm.split_predictions(one.predictions)[1] is None


# --------------------------------------------------------------------------- combining seeds
def test_quantile_average_is_the_levelwise_mean():
    a = np.array([[0.1, 0.2, 0.4]])
    b = np.array([[0.3, 0.4, 0.6]])
    assert qm.combine_seeds([a, b], [0.1, 0.5, 0.9], "qavg") == pytest.approx(
        np.array([[0.2, 0.3, 0.5]])
    )
    with pytest.raises(ValueError, match="ensemble rule"):
        qm.combine_seeds([a, b], [0.1, 0.5, 0.9], "median")


def test_mixture_of_identical_seeds_is_that_seed():
    taus = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    Q = np.sort(np.random.default_rng(0).uniform(0, 0.5, (50, len(taus))), axis=1)
    mix = qm.combine_seeds([Q, Q, Q], taus, "mixture", grid_size=2000)
    assert mix == pytest.approx(Q, abs=2e-3)


def test_mixture_of_two_point_masses_splits_the_probability():
    taus = [0.1, 0.25, 0.5, 0.75, 0.9]
    a, b = np.full((1, 5), 0.1), np.full((1, 5), 0.3)
    mix = qm.combine_seeds([a, b], taus, "mixture")[0]
    assert mix[:2] == pytest.approx([0.1, 0.1]) and mix[3:] == pytest.approx([0.3, 0.3])
    # the level-wise average puts everything at 0.2 instead: it hides the disagreement
    assert qm.combine_seeds([a, b], taus, "qavg")[0] == pytest.approx(np.full(5, 0.2))


def test_mixture_widens_where_seeds_disagree_and_chunks_agree():
    from scipy.stats import norm

    taus = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    shape = 0.02 * norm.ppf(taus)
    Qs = [0.3 + d + np.tile(shape, (30, 1)) for d in (-0.03, 0.0, 0.03)]  # seeds shifted
    qavg = qm.combine_seeds(Qs, taus, "qavg")
    mix = qm.combine_seeds(Qs, taus, "mixture")
    w = lambda Q: Q[:, 5] - Q[:, 1]  # noqa: E731  (80% interval: q0.9 - q0.1)
    assert (w(mix) > 1.3 * w(qavg)).all()
    assert w(qavg) == pytest.approx(w(Qs[0]))  # averaging shifted copies keeps the shape
    assert qm.combine_seeds(Qs, taus, "mixture", chunk=7) == pytest.approx(mix)


def test_ensemble_config_is_validated():
    d = load_lgbm_quantile().model_dump()
    for bad in (
        {"seeds": [1], "ensemble": {"combine": ["qavg"]}},
        {"ensemble": {"combine": []}},
        {"ensemble": {"combine": ["qavg", "qavg"]}},
        {"ensemble": {"combine": ["median"]}},
    ):
        with pytest.raises(ValidationError):
            LgbmQuantileCfg(**(d | bad))


def test_conformal_step_adds_corrected_models(synthetic):
    cfg = _cfg(conformal={"scales": ["raw", "log"]})
    res = qm.run(synthetic, cfg)
    names = [qm.model_name(f, t) for f in cfg.feature_sets for t in cfg.transforms]
    cp_names = [n + qm.CP_SUFFIX for n in names]
    assert set(cp_names) <= set(res.summary["model"]) and set(cp_names) <= set(res.losses)
    for n in cp_names:
        Q = res.predictions[[qm.col(n, t) for t in cfg.quantiles]].to_numpy()
        assert (np.diff(Q, axis=1) >= 0).all() and Q.min() >= 0 and Q.max() <= 1
    # one chosen scale per model, both scales' shifts recorded, one shift per level
    sh = res.shifts
    assert sh.groupby("model")["scale"].nunique().eq(2).all()
    assert sh[sh["chosen"]].groupby("model")["scale"].nunique().eq(1).all()
    assert len(sh) == len(names) * 2 * len(cfg.quantiles)
    # the out-of-fold table covers every training row, one fold per training year
    assert res.oof["fold"].nunique() == 4
    assert {qm.col(n, t) for n in names for t in cfg.quantiles} <= set(res.oof.columns)
    # the corrected 2023 forecast is the uncorrected one moved by the recorded shifts
    from outage.evaluation import conformal as cp

    n = names[0]
    row = sh[(sh["model"] == n) & sh["chosen"]].sort_values("tau")
    Q0 = res.predictions[[qm.col(n, t) for t in cfg.quantiles]].to_numpy()
    expect = cp.apply_shifts(Q0, row["shift"].to_numpy(), row["scale"].iloc[0], cfg.log_eps)
    got = res.predictions[[qm.col(n + qm.CP_SUFFIX, t) for t in cfg.quantiles]].to_numpy()
    assert got == pytest.approx(expect)
