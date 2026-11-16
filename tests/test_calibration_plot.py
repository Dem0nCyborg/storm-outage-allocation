"""Calibration plot: the per-level bootstrap behind it, prediction loading, and rendering."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from outage import paths
from outage.evaluation.calibration import level_coverage_bootstrap
from outage.viz import calibration as vc

TAUS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


def _preds(n_storms=200, per_storm=8, spread=1.0, seed=0):
    """A calibrated forecast ('good'), an overconfident one ('narrow'), one per storm-county."""
    rng = np.random.default_rng(seed)
    storms = np.repeat([f"s{i:03d}" for i in range(n_storms)], per_storm)
    m = rng.uniform(0.2, 0.6, len(storms))
    y = m + 0.05 * rng.normal(size=len(storms))
    df = pd.DataFrame({"storm_id": storms, "peak_frac": y})
    for name, s in (("good", 0.05), ("narrow", 0.025)):
        for t in TAUS:
            df[f"{name}@{t:g}"] = m + spread * s * norm.ppf(t)
    return df


def test_level_bootstrap_finds_the_diagonal_for_a_calibrated_forecast():
    df = _preds()
    Q = df[[f"good@{x:g}" for x in TAUS]]
    t = level_coverage_bootstrap(df["storm_id"], df["peak_frac"], Q, TAUS, n_resamples=300)
    assert list(t.columns) == ["tau", "share_below", "lo", "hi", "gap"]
    assert (t["lo"] <= t["share_below"]).all() and (t["share_below"] <= t["hi"]).all()
    assert t["gap"].abs().max() < 0.04
    assert ((t["lo"] <= t["tau"]) & (t["tau"] <= t["hi"])).mean() >= 0.75


def test_level_bootstrap_shows_an_overconfident_forecast_off_the_diagonal():
    df = _preds()
    Q = df[[f"narrow@{x:g}" for x in TAUS]]
    t = level_coverage_bootstrap(df["storm_id"], df["peak_frac"], Q, TAUS, n_resamples=300)
    t = t.set_index("tau")
    assert t.loc[0.05, "gap"] > 0.05 and t.loc[0.95, "gap"] < -0.05  # too narrow at both ends
    assert t.loc[0.05, "lo"] > 0.05 and t.loc[0.95, "hi"] < 0.95


def test_curve_has_one_block_per_model_and_refuses_unknown_models():
    df = _preds()
    c = vc.curve(df, ["good", "narrow"], TAUS, n_resamples=50)
    assert c.groupby("model").size().to_dict() == {"good": 8, "narrow": 8}
    assert (
        c.groupby("model")["calibration_error"].first()["narrow"]
        > 2 * c.groupby("model")["calibration_error"].first()["good"]
    )
    with pytest.raises(KeyError, match="no quantile columns"):
        vc.curve(df, ["missing"], TAUS, n_resamples=10)


def test_predictions_and_ensemble_file_are_joined_row_for_row(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    df = _preds(n_storms=5)
    single = df[["storm_id", "peak_frac"] + [c for c in df if c.startswith("good@")]]
    ens = df[["storm_id", "peak_frac"] + [c for c in df if c.startswith("narrow@")]]
    with pytest.raises(FileNotFoundError, match="quantile"):
        vc.load_predictions()
    single.to_parquet(tmp_path / "quantile_predictions_val.parquet")
    assert "narrow@0.5" not in vc.load_predictions().columns  # no ensemble file: single only
    ens.astype({c: "float32" for c in ens if "@" in c}).to_parquet(
        tmp_path / "quantile_ensemble_predictions_val.parquet"
    )
    both = vc.load_predictions()
    assert {"good@0.5", "narrow@0.5"} <= set(both.columns)
    assert both["narrow@0.5"].dtype == float
    ens.iloc[::-1].to_parquet(tmp_path / "quantile_ensemble_predictions_val.parquet")
    with pytest.raises(RuntimeError, match="not aligned"):
        vc.load_predictions()


def test_labels_are_spread_apart_in_order():
    pos = vc._spread_labels([0.0, 0.1, -2.0], min_gap=0.5)
    assert pos[2] == -2.0 and pos[0] == 0.0 and pos[1] == pytest.approx(0.5)


def test_plot_renders_and_caps_the_series(tmp_path):
    df = _preds(n_storms=40)
    c = vc.curve(df, ["good", "narrow"], TAUS, n_resamples=50)
    out = tmp_path / "cal.png"
    vc.plot(c, out)
    assert out.stat().st_size > 20_000
    many = pd.concat([c, c.assign(model="x"), c.assign(model="y")], ignore_index=True)
    with pytest.raises(ValueError, match="at most 3"):
        vc.plot(many, tmp_path / "no.png")
