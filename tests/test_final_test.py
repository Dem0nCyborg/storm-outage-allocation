"""The one-time 2024 test: frozen settings, no 2024 label reaches a model, guards hold."""

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.evaluation import final_test as ft


def _panel():
    from test_lgbm_point import _panel as base

    return base(storms_per_year=30, counties=8)


def _cfg():
    from test_lgbm_point import _small_cfg

    return _small_cfg()


def _chosen(cfg, rounds=40):
    return pd.DataFrame(
        [
            {"feature_set": f, "transform": t, "num_leaves": 15, "best_iteration": rounds}
            for f in cfg.feature_sets
            for t in cfg.transforms
        ]
    )


# --------------------------------------------------------------------------- range check
def test_range_check_flags_a_shifted_feature():
    rng = np.random.default_rng(0)
    p = pd.DataFrame({"ok": rng.normal(size=2000), "shifted": rng.normal(size=2000)})
    p.loc[1500:, "shifted"] += 5  # the "test" rows live far outside the reference range
    rc = ft.range_check(p, ["ok", "shifted"], np.arange(1500), np.arange(1500, 2000))
    assert rc.iloc[0]["feature"] == "shifted" and rc.iloc[0]["excess_pp"] > 90
    assert abs(rc.set_index("feature").loc["ok", "excess_pp"]) < 5


# --------------------------------------------------------------------------- refit
def test_refit_uses_frozen_settings_and_never_sees_test_labels():
    p, cfg = _panel(), _cfg()
    chosen = _chosen(cfg, rounds=37)
    pred, models = ft.refit_and_predict(p, chosen, cfg)
    assert all(m.booster_.num_trees() == 37 for m in models.values())
    assert set(pred["issue_time"].dt.year) == {2024}

    tampered = p.copy()
    test = tampered["issue_time"].dt.year == 2024
    tampered.loc[test, "peak_frac"] = 0.999  # any leak of 2024 labels would change predictions
    pred2, _ = ft.refit_and_predict(tampered, chosen, cfg)
    for c in [c for c in pred.columns if c.startswith("lgbm_") or c.startswith("climatology")]:
        assert np.array_equal(pred[c], pred2[c]), c


def test_persistence_on_2024_only_uses_outcomes_known_at_issue_time():
    p, cfg = _panel(), _cfg()
    pred, _ = ft.refit_and_predict(p, _chosen(cfg), cfg)
    # every persistence value is a label from a storm that ended before the row's issue time
    ended = p[["fips", "label_end", "peak_frac"]]
    for _, r in pred.sample(20, random_state=1).iterrows():
        known = ended[(ended["fips"] == r["fips"]) & (ended["label_end"] < r["issue_time"])]
        if len(known):
            last = known.sort_values("label_end")["peak_frac"].iloc[-1]
            assert r["persistence"] == pytest.approx(last)


def test_score_covers_every_model():
    p, cfg = _panel(), _cfg()
    pred, _ = ft.refit_and_predict(p, _chosen(cfg), cfg)
    s = ft.score(pred, "peak_frac")
    expect = {"climatology_mean", "climatology_median", "persistence"} | {
        f"lgbm_{f}_{t}" for f in cfg.feature_sets for t in cfg.transforms
    }
    assert set(s["model"]) == expect


# --------------------------------------------------------------------------- guards
def test_settings_from_a_different_config_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    cfg = _cfg()
    _chosen(cfg).assign(config_hash="not-this-config").to_parquet(
        tmp_path / "lgbm_point_val.parquet"
    )
    with pytest.raises(RuntimeError, match="config changed"):
        ft.frozen_settings(cfg)


def test_missing_tuning_results_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="make train"):
        ft.frozen_settings(_cfg())


def test_second_run_is_refused_without_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(paths, "ROOT", tmp_path.parent)
    (tmp_path / ft.RESULT).write_bytes(b"")
    with pytest.raises(SystemExit, match="has been run"):
        ft.main([])


@pytest.mark.parametrize(
    "val, test, expect",
    [
        ("model better", "model better", "same"),
        ("model better", "no clear difference", "changed"),
        ("no clear difference", "model better", "changed"),
        ("model better", "reference better", "REVERSED"),
    ],
)
def test_holds(val, test, expect):
    assert ft.holds(val, test) == expect
