"""LightGBM point model: transforms, grid, determinism, and an end-to-end run on a synthetic panel
whose outages are driven by the (perfect-forecast) gust, so a working model must beat climatology
and the full feature set must beat pre_storm."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from outage import paths
from outage.config import LgbmPointCfg, load_lgbm_point
from outage.models import lgbm_point as lp
from outage.models.naive import Climatology

needs_data = pytest.mark.skipif(not paths.PANEL.exists(), reason="run `make data` first")


def _small_cfg(**over) -> LgbmPointCfg:
    """The real config, made quick: one grid point, few rounds."""
    d = load_lgbm_point().model_dump()
    d.update(max_rounds=300, early_stopping_rounds=30, grid={"num_leaves": [15]})
    d["fixed"] = {**d["fixed"], "learning_rate": 0.1, "min_child_samples": 10}
    d.update(over)
    return LgbmPointCfg(**d)


def _panel(seed=1, storms_per_year=40, counties=12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(2019, 2025):
        for s in range(storms_per_year):
            issue = pd.Timestamp(f"{y}-01-05") + pd.Timedelta(days=int(rng.integers(0, 340)))
            storm_gust = rng.uniform(20, 70)  # one storm, one wind field
            for c in rng.choice(30, counties, replace=False):
                fips = f"{['34', '36', '42'][c % 3]}{c:03d}"
                gust = storm_gust + rng.normal(0, 5)
                peak = 0.002 * np.exp(0.07 * (gust - 30)) * rng.lognormal(0, 0.3)
                rows.append(
                    {
                        "storm_id": f"{issue:%Y%m%d}_{s:02d}",
                        "fips": fips,
                        "state_fips": fips[:2],
                        "issue_time": issue,
                        "label_end": issue + pd.Timedelta(days=5),
                        "fc_max_gust": gust,
                        "fc_storm_type": rng.choice(["Thunderstorm Wind", "Winter Storm"]),
                        "pre_max_gust_24h": rng.uniform(5, 30),  # unrelated to the outcome
                        "county_lat": 40 + c / 10,
                        "hist_now_frac": rng.uniform(0, 0.001),
                        "cal_month": issue.month,
                        "peak_frac": float(np.clip(peak, 0, 1)),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- transforms
def test_transforms_round_trip_and_stay_in_range():
    y = np.array([0.0, 1e-5, 0.005, 0.3, 1.0])
    for kind in ("raw", "log"):
        tf = lp.Transform(kind, 1e-4)
        assert np.isfinite(tf.forward(y)).all()  # log of an exact zero is fine
        assert tf.inverse(tf.forward(y)) == pytest.approx(y, abs=1e-12)
    assert lp.Transform("raw").inverse([-0.2, 1.4]).tolist() == [0.0, 1.0]
    assert lp.Transform("log", 1e-4).inverse([-50.0, 5.0]).tolist() == [0.0, 1.0]


def test_unknown_transform_is_an_error():
    with pytest.raises(ValueError):
        lp.Transform("sqrt").forward([0.1])


# --------------------------------------------------------------------------- config / grid
def test_grid_has_every_combination():
    cfg = load_lgbm_point()
    pts = lp.grid_points(cfg)
    assert len(pts) == np.prod([len(v) for v in cfg.grid.values()])
    assert len({tuple(sorted(p.items())) for p in pts}) == len(pts)


def test_a_parameter_cannot_be_both_fixed_and_tuned():
    d = load_lgbm_point().model_dump()
    d["fixed"]["num_leaves"] = 31
    with pytest.raises(ValidationError, match="both fixed and in the grid"):
        LgbmPointCfg(**d)


# --------------------------------------------------------------------------- fitting
def test_fit_is_deterministic():
    p = _panel()
    X = p[["fc_max_gust", "pre_max_gust_24h"]]
    z = np.log(p["peak_frac"] + 1e-4).to_numpy()
    cfg, params = _small_cfg(), {"num_leaves": 15}
    a, la = lp.fit_one(X[:2000], z[:2000], X[2000:], z[2000:], cfg, params)
    b, lb = lp.fit_one(X[:2000], z[:2000], X[2000:], z[2000:], cfg, params)
    assert la == lb
    assert np.array_equal(a.predict(X), b.predict(X))


def test_end_to_end_on_a_synthetic_panel():
    p = _panel()
    cfg = _small_cfg(grid={"num_leaves": [7, 15]})
    best, grid, models = lp.run(p, cfg)
    pairs = {(f, t) for f in cfg.feature_sets for t in cfg.transforms}
    assert set(zip(best["feature_set"], best["transform"], strict=True)) == pairs
    assert len(grid) == 2 * len(pairs) and set(models) == pairs
    # the chosen row is the one with the lowest validation loss in its group
    for _, b in best.iterrows():
        g = grid[(grid["feature_set"] == b["feature_set"]) & (grid["transform"] == b["transform"])]
        assert b["val_loss"] == g["val_loss"].min()
    assert (best["best_iteration"] <= cfg.max_rounds).all()

    # outcome is driven by fc_max_gust: the full set must win, and beat climatology
    from outage.evaluation.splits import time_split

    s = time_split(p)
    clim = Climatology("mean", min_storms=1).fit(p.iloc[s.train]).predict(p.iloc[s.val])
    clim_mae = np.abs(clim - p["peak_frac"].iloc[s.val].to_numpy()).mean()
    full = best[best["feature_set"] == "full"]["mae"].min()
    pre = best[best["feature_set"] == "pre_storm"]["mae"].min()
    assert full < 0.6 * clim_mae
    assert full < 0.6 * pre

    imp = lp.importance(models)
    for _, g in imp.groupby(["feature_set", "transform"]):
        assert g["gain_pct"].sum() == pytest.approx(100)
    top_full = imp[imp["feature_set"] == "full"].groupby("transform")["feature"].first()
    assert (top_full == "fc_max_gust").all()


def test_validation_predictions_table():
    p = _panel()
    cfg = _small_cfg()
    best, _, models = lp.run(p, cfg)
    pred = lp.predictions_val(p, models, cfg)
    lgbm_cols = [f"lgbm_{f}_{t}" for f in cfg.feature_sets for t in cfg.transforms]
    base_cols = ["climatology_mean", "climatology_median", "persistence"]
    assert set(lgbm_cols + base_cols) <= set(pred.columns)
    assert pred[lgbm_cols + base_cols].notna().all().all()
    # the saved predictions reproduce the reported MAE exactly
    for _, b in best.iterrows():
        col = f"lgbm_{b['feature_set']}_{b['transform']}"
        assert np.abs(pred[col] - pred["peak_frac"]).mean() == pytest.approx(b["mae"])


def test_labels_and_keys_never_reach_the_model():
    p = _panel()
    _, _, models = lp.run(p, _small_cfg())
    for m in models.values():
        used = set(m.booster_.feature_name())
        assert not used & {"peak_frac", "storm_id", "fips", "issue_time", "label_end"}


# --------------------------------------------------------------------------- real data
@needs_data
def test_real_panel_quick_fit():
    p = pd.read_parquet(paths.PANEL)
    cfg = _small_cfg()
    best, _, _ = lp.run(p, cfg)
    assert len(best) == len(cfg.feature_sets) * len(cfg.transforms)
    assert best[["mae", "rmse", "mae_top_decile"]].notna().all().all()
