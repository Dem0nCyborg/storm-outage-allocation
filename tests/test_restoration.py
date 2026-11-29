"""Phase 5 restoration: labels, inputs, survival summaries, the candidates, the choice and the
one-time 2024 test (frozen settings, refits without a validation block, guards)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.config import RestorationModelCfg, load_lgbm_point, load_restoration, load_targets
from outage.evaluation import final_test_restoration as ft
from outage.evaluation import restoration_val as rv
from outage.models import restoration as R

UTC = "UTC"


def _t(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


def _labels_panel(rows) -> pd.DataFrame:
    """rows: (peak_time, restoration_hours, censored, truncated, label_end, usable)."""
    df = pd.DataFrame(
        rows,
        columns=["peak_time", "restoration_hours", "restoration_censored", "truncated",
                 "label_end", "restoration_usable"],
    )  # fmt: skip
    for c in ("peak_time", "label_end"):
        df[c] = pd.to_datetime(df[c], utc=True, format="mixed")
    return df


# ---------------------------------------------------------------- config
def test_config_loads_in_order_and_reaches_the_horizon():
    cfg = load_restoration()
    assert cfg.models[0] == "median_all" and "lgbm_hazard" in cfg.models
    assert cfg.hazard.bin_edges_h[0] == 0 and cfg.hazard.bin_edges_h[-1] >= R.HORIZON_H
    assert cfg.size_bins[0] == R.MIN_PEAK_FRAC


def test_config_rejects_candidates_out_of_order_and_bad_edges():
    d = load_restoration().model_dump()
    with pytest.raises(ValueError, match="order of simplicity"):
        RestorationModelCfg(**{**d, "models": ["lgbm_log", "median_all"]})
    bad = {**d, "hazard": {"bin_edges_h": [0, 2, 1, 168]}}
    with pytest.raises(ValueError, match="increase"):
        RestorationModelCfg(**bad)


def test_post_window_starts_where_the_forecast_window_ends():
    """post_* must not overlap fc_* (targets.yaml weather.post_event_hours)."""
    assert load_restoration().features.post_start_h >= load_targets().weather.post_event_hours


# ---------------------------------------------------------------- labels
def test_labels_censor_at_the_next_storm_only_for_truncated_rows():
    p = _labels_panel([
        ("2020-01-01 00:00", 30.0, False, True, "2020-01-01 10:00", True),   # next storm at 10h
        ("2020-01-01 00:00", 30.0, False, False, "2020-01-01 10:00", True),  # window end, no storm
        ("2020-01-01 00:00", 8.0, False, True, "2020-01-01 10:00", True),    # restored before it
    ])  # fmt: skip
    lab = R.survival_labels(p)
    assert lab["T"].tolist() == [10.0, 30.0, 8.0]
    assert lab["E"].tolist() == [False, True, True]
    assert lab["reason"].tolist() == ["next_storm", "restored", "restored"]


def test_labels_censor_at_the_block_boundary_and_keep_phase1_censoring():
    p = _labels_panel([
        ("2022-12-31 20:00", 12.0, False, False, "2023-01-05", True),  # ends after Jan 1
        ("2022-06-01 00:00", 168.0, True, False, "2022-06-06", True),  # Phase 1 censored
        ("2022-06-01 00:00", 5.0, False, False, "2022-06-06", False),  # not usable: no label
    ])  # fmt: skip
    lab = R.survival_labels(p, _t("2023-01-01"))
    assert len(lab) == 2
    assert lab["T"].tolist() == [4.0, 168.0]
    assert lab["E"].tolist() == [False, False]
    assert lab["reason"].tolist() == ["block", "horizon"]


def test_labels_followed_for_less_than_one_slot_are_dropped():
    p = _labels_panel([("2020-01-01 00:00", 6.0, False, True, "2020-01-01 00:00", True)])
    assert R.survival_labels(p).empty


# ---------------------------------------------------------------- history features
def test_history_uses_only_restorations_that_ended_before_issue_time():
    known = pd.DataFrame(
        {
            "fips": ["A", "A", "A", "B"],
            "ended": pd.to_datetime(["2019-01-01", "2020-05-31 23:00", "2020-06-01 01:00",
                                     "2020-01-01"], utc=True, format="mixed"),  # fmt: skip
            "hours": [2.0, 10.0, 99.0, 5.0],
        }
    )
    rows = pd.DataFrame({"fips": ["A", "C"], "issue_time": [_t("2020-06-01"), _t("2020-06-01")]})
    h = R.restoration_history(rows, known, years=3)
    assert h["hist_rest_n_3y"].tolist() == [2, 0]  # the 99h restoration ended after issue time
    assert h["hist_rest_median_3y"].iloc[0] == 6.0 and np.isnan(h["hist_rest_median_3y"].iloc[1])
    h1 = R.restoration_history(rows.iloc[:1], known, years=1)
    assert h1["hist_rest_n_3y"].tolist() == [1]  # 2019-01-01 is more than a year back


def test_known_restorations_end_at_peak_plus_duration_and_skip_censored():
    p = _labels_panel([
        ("2020-01-01 00:00", 6.0, False, False, "2020-01-06", True),
        ("2020-01-01 00:00", 30.0, False, True, "2020-01-01 10:00", True),  # censored: unknown end
    ])  # fmt: skip
    p["fips"] = ["A", "A"]
    k = R.known_restorations(p)
    assert len(k) == 1 and k["ended"].iloc[0] == _t("2020-01-01 06:00")


@pytest.mark.skipif(not paths.PANEL.exists(), reason="needs data/processed/panel.parquet")
def test_real_history_features_never_see_the_future():
    panel = pd.read_parquet(paths.PANEL)
    known = R.known_restorations(panel)
    rows = panel.sample(300, random_state=0)[["fips", "issue_time"]]
    h = R.restoration_history(rows, known)
    for (i, r), n in zip(rows.iterrows(), h["hist_rest_n_3y"], strict=True):
        k = known[(known["fips"] == r["fips"]) & (known["ended"] < r["issue_time"])]
        k = k[k["ended"] >= r["issue_time"] - pd.Timedelta(days=3 * 365)]
        assert n == len(k), i


# ---------------------------------------------------------------- post-storm weather
def _weather(start="2020-01-01", hours=48, **cols):
    idx = pd.date_range(start, periods=hours, freq="h", tz=UTC)
    base = {"temperature_2m": 5.0, "precipitation": 0.0, "snowfall": 0.0, "wind_gusts_10m": 10.0}
    return pd.DataFrame({k: cols.get(k, v) for k, v in base.items()}, index=idx)


def test_post_weather_window_is_open_closed_and_sums_correctly():
    w = _weather(precipitation=1.0)
    w.loc[_t("2020-01-01 06:00"), "wind_gusts_10m"] = 80.0  # at the start: excluded
    w.loc[_t("2020-01-02 00:00"), "wind_gusts_10m"] = 40.0  # at the end: included
    f = R.post_weather_features(w, _t("2020-01-01 06:00"), _t("2020-01-02 00:00"))
    assert f["post_weather_hours"] == 18
    assert f["post_max_gust"] == 40.0 and f["post_hours_gust_ge_35kt"] == 1
    assert f["post_total_precip"] == pytest.approx(18.0) and f["post_freezing_precip"] == 0.0


def test_post_weather_freezing_precip_removes_the_snow_water():
    w = _weather(temperature_2m=-1.0, precipitation=2.0, snowfall=0.7)
    f = R.post_weather_features(w, _t("2020-01-01 00:00"), _t("2020-01-01 01:00"))
    assert f["post_freezing_precip"] == pytest.approx(2.0 - 0.7 * 10 / 7)
    assert R.post_weather_features(w, _t("2021-01-01"), _t("2021-01-02")) == {
        "post_weather_hours": 0
    }


# ---------------------------------------------------------------- inputs
def test_feature_columns_add_peak_post_and_history_and_no_outcomes():
    from outage.features.tabular import feature_set

    cols = list(pd.read_parquet(paths.PANEL).columns) if paths.PANEL.exists() else None
    if cols is None:
        pytest.skip("needs data/processed/panel.parquet")
    cols = cols + [R.PEAK_COLUMN, "post_weather_hours", *R.POST_COLUMNS, *R.HIST_COLUMNS]
    full = R.feature_columns(cols)
    base = feature_set([c for c in cols if c in pd.read_parquet(paths.PANEL).columns], "full")
    assert full[: len(base)] == list(base.columns)
    assert R.PEAK_COLUMN in full and set(R.POST_COLUMNS) <= set(full)
    assert set(R.HIST_COLUMNS) <= set(full) and "post_weather_hours" not in full
    outcomes = {"peak_time", "peak_spiky", "peak_sustained_1h_frac", "restoration_hours",
                "customer_hours_lost", "peak_frac"}  # fmt: skip
    assert not outcomes & set(full)
    no_post = R.feature_columns(cols, ablation=True)
    assert not set(R.POST_COLUMNS) & set(no_post) and len(no_post) == len(full) - 6


def test_size_bins_clamp_values_outside_the_edges():
    edges = [0.01, 0.02, 0.05, 1.0]
    assert R.size_bin([0.001, 0.015, 0.02, 0.5, 2.0], edges).tolist() == [0, 0, 1, 2, 2]


# ---------------------------------------------------------------- survival summaries
def test_summarize_matches_the_exponential_distribution():
    lam = 0.1
    S = np.exp(-lam * R.GRID_H)[None, :]
    med, mean = R.summarize(S)
    assert med[0] == pytest.approx(np.log(2) / lam, abs=0.01)
    assert mean[0] == pytest.approx((1 - np.exp(-lam * R.HORIZON_H)) / lam, rel=1e-3)


def test_summarize_caps_at_the_horizon_and_repairs_non_monotone_curves():
    S = np.ones((2, len(R.GRID_H)))
    S[1, 5:] = 0.2
    S[1, 8] = 0.9  # a bump: the curve is made monotone first
    S[1, 20:] = 0.0
    med, mean = R.summarize(S)
    assert med[0] == R.HORIZON_H and mean[0] == pytest.approx(R.HORIZON_H)
    assert R.GRID_H[4] < med[1] <= R.GRID_H[5]
    assert mean[1] == pytest.approx(1.0 + 0.125 * 0.8 + 0.2 * 3.75 + 0.025, abs=1e-9)


def test_km_curve_matches_lifelines():
    from lifelines import KaplanMeierFitter

    rng = np.random.default_rng(1)
    T = np.round(rng.exponential(8, 400) / 0.25 + 1) * 0.25
    E = rng.random(400) > 0.2
    S = R.km_curve(T, E)
    km = KaplanMeierFitter().fit(T, E).survival_function_at_times(R.GRID_H).to_numpy()
    np.testing.assert_allclose(S, km, atol=1e-12)


# ---------------------------------------------------------------- discrete-time hazard
def test_expand_hazard_rows_and_targets():
    edges = [0, 1, 2, 4, 168]
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    Xl, y = R.expand_hazard(X, T=[1.5, 3.0, 2.0], E=[True, False, False], edges=edges)
    # restored in bin 1 -> bins 0,1; censored at 3h -> bins 0,1 (bin 2 only partly seen);
    # censored exactly at the 2h edge -> bins 0,1
    assert Xl["hazard_bin"].tolist() == [0, 1, 0, 1, 0, 1]
    assert y.tolist() == [0, 1, 0, 0, 0, 0]
    assert Xl["x"].tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]


def test_expand_hazard_event_on_an_edge_falls_in_the_bin_it_closes():
    Xl, y = R.expand_hazard(pd.DataFrame({"x": [0.0]}), [2.0], [True], [0, 1, 2, 4, 168])
    assert Xl["hazard_bin"].tolist() == [0, 1] and y.tolist() == [0, 1]


def test_hazard_curves_hit_the_product_at_each_edge():
    edges = [0, 1, 2, 4, 168]
    h = np.array([[0.1, 0.2, 0.3, 0.5]])
    S = R.hazard_curves(h, edges)
    g = R.GRID_H
    for e, want in zip(edges[1:], np.cumprod(1 - h[0]), strict=True):
        assert S[0, np.searchsorted(g, e)] == pytest.approx(want)
    assert S[0, 0] == 1.0 and (np.diff(S[0]) <= 1e-12).all()


# ---------------------------------------------------------------- linear-model inputs
def test_standardizer_uses_training_statistics_only():
    tr = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], "b": [5.0, 5.0, 5.0, 5.0]})
    st = R.Standardizer.fit(tr)
    assert "b" not in st.mean and st.flags == ["a"]
    Z = st.transform(pd.DataFrame({"a": [np.nan, 10.0], "b": [1.0, 2.0]}))
    assert list(Z.columns) == ["a", "a__missing"]
    assert Z["a"].iloc[0] == pytest.approx((2.0 - st.mean["a"]) / st.sd["a"])
    assert Z["a__missing"].iloc[0] > 0 > Z["a__missing"].iloc[1]


# ---------------------------------------------------------------- candidates end to end
def _synthetic(n, rng, start="2019-03-01"):
    """Durations that grow with the peak and with x; 10% censored."""
    peak = rng.uniform(0.01, 0.4, n)
    x = rng.normal(size=n)
    T = np.exp(1.0 + 0.8 * np.log(peak / 0.01) / np.log(40) * 2 + 0.5 * x + rng.normal(0, 0.4, n))
    T = np.clip(np.round(T / 0.25) * 0.25, 0.25, 160)
    E = rng.random(n) > 0.1
    frame = pd.DataFrame(
        {
            "peak_frac": peak,
            R.PEAK_COLUMN: np.log10(peak),
            "x": x,
            "issue_time": pd.date_range(start, periods=n, freq="2D", tz=UTC),  # several years
        }
    )
    lab = pd.DataFrame({"T": T, "E": E, "reason": np.where(E, "restored", "next_storm")})
    return frame, lab


def _small_lgbm():
    return load_lgbm_point().model_copy(
        update={"max_rounds": 60, "early_stopping_rounds": 20,
                "grid": {"num_leaves": [7], "min_child_samples": [20]}}  # fmt: skip
    )


@pytest.mark.parametrize("name", ["weibull_aft", "cox_ph", "lgbm_log", "lgbm_hazard"])
def test_candidates_fit_predict_and_rank_by_the_driving_feature(name):
    rng = np.random.default_rng(3)
    tr, lab_tr = _synthetic(800, rng)
    va, lab_va = _synthetic(300, rng, start="2023-01-02")
    base = load_restoration()
    cfg = base.model_copy(
        update={"linear": base.linear.model_copy(update={"penalizer_grid": [0.01]})}
    )
    cols = [R.PEAK_COLUMN, "x"]
    m, tuning = R.fit(name, tr, lab_tr, va, lab_va, cols, cfg, _small_lgbm())
    assert len(tuning) >= 1 and tuning["val_loss"].notna().all()
    med, mean = m.predict(va)
    assert med.shape == mean.shape == (len(va),)
    assert (med > 0).all() and (med <= R.HORIZON_H).all() and (mean <= R.HORIZON_H + 1e-9).all()
    assert np.corrcoef(med, va["x"])[0, 1] > 0.3  # longer predicted where x makes it longer
    assert np.mean(mean >= med) > 0.9  # right-skewed durations: mean above median
    # Phase 6 interface: a larger peak never shortens the median by much on average
    lo, _ = R.predict(m, va, np.full(len(va), 0.02))
    hi, _ = R.predict(m, va, np.full(len(va), 0.30))
    assert hi.mean() > lo.mean()


def test_kaplan_meier_baselines_and_peak_override():
    rng = np.random.default_rng(4)
    tr, lab = _synthetic(1000, rng)
    cfg = load_restoration()
    m_all = R.fit_km("median_all", tr, lab, cfg)
    m_size = R.fit_km("median_by_size", tr, lab, cfg)
    med_all, _ = m_all.predict(tr)
    assert np.unique(med_all).size == 1
    small, _ = R.predict(m_size, tr.iloc[:5], [0.001] * 5)  # clipped to 1%: first bin
    big, _ = R.predict(m_size, tr.iloc[:5], [0.5] * 5)
    assert (big > small).all()


def test_saved_model_round_trips_and_checks_the_config(tmp_path):
    rng = np.random.default_rng(5)
    tr, lab = _synthetic(200, rng)
    m = R.fit_km("median_by_size", tr, lab, load_restoration())
    R.save_model(m, tmp_path / "m.pkl", "abc")
    got = R.load_model(tmp_path / "m.pkl", "abc")
    np.testing.assert_array_equal(got.predict(tr)[0], m.predict(tr)[0])
    with pytest.raises(ValueError, match="config"):
        R.load_model(tmp_path / "m.pkl", "xyz")


# ---------------------------------------------------------------- scoring and choice
def _pred(n=200, rng=None):
    rng = rng or np.random.default_rng(6)
    T = rng.exponential(8, n) + 0.25
    return pd.DataFrame(
        {
            "storm_id": np.repeat(np.arange(n // 4), 4).astype(str),
            "peak_frac": rng.uniform(0.01, 0.5, n),
            "peak_customers_out": rng.integers(100, 5000, n),
            "peak_spiky": rng.random(n) < 0.1,
            "T": T,
            "E": np.r_[np.ones(n - 10, bool), np.zeros(10, bool)],
            "good__median": T,
            "good__mean": T,
            "noisy__median": T + rng.normal(0, 3, n),
            "noisy__mean": 2 * T,
        }
    )


def test_score_table_on_perfect_and_noisy_predictions():
    s = rv.score_table(_pred()).set_index("model")
    assert s.loc["good", "mae"] == 0 and s.loc["good", "c_index"] == pytest.approx(1.0)
    assert s.loc["good", "mean_bias_pct"] == pytest.approx(0.0)
    assert s.loc["noisy", "mean_bias_pct"] == pytest.approx(100.0)
    assert s.loc["noisy", "mae"] > 0 and s.loc["good", "n_censored"] == 10


def test_bootstrap_finds_the_clear_winner_and_ties_identical_models():
    p = _pred()
    p["same__median"] = p["noisy__median"]
    _, d = rv.bootstrap_mae(p, ["good", "noisy", "same"],
                            [("good", "noisy"), ("same", "noisy")], 300, 0, 0.95)  # fmt: skip
    d = d.loc[d["metric"] == "mae"].set_index("model")
    assert d.loc["good", "verdict"] == "model better"
    assert d.loc["same", "verdict"] == "no clear difference" and d.loc["same", "diff"] == 0


def test_tie_rule_picks_the_simplest_model_not_clearly_beaten():
    order = ["a", "b", "c", "d"]
    rows = [
        ("b", "a", "model better"), ("c", "a", "model better"), ("d", "a", "model better"),
        ("c", "b", "no clear difference"), ("d", "b", "no clear difference"),
        ("d", "c", "model better"),
    ]  # fmt: skip
    diffs = pd.DataFrame(rows, columns=["model", "reference", "verdict"]).assign(metric="mae")
    chosen, table = rv.choose(diffs, order)
    assert chosen == "b" and table.loc[table["chosen"], "model"].tolist() == ["b"]
    assert table.set_index("model").loc["a", "clearly_beaten_by"] == "b, c, d"


def test_all_pairs_put_the_more_complex_model_first():
    assert rv.all_pairs(["a", "b", "c"]) == [("b", "a"), ("c", "a"), ("c", "b")]


# ---------------------------------------------------------------- one-time 2024 test
def test_frozen_params_take_the_lowest_validation_loss_per_model():
    tuning = pd.DataFrame(
        {
            "model": ["cox_ph", "cox_ph", "lgbm_log", "lgbm_log"],
            "param": ["penalizer=0.01", "penalizer=0.1",
                      "{'num_leaves': 15, 'min_child_samples': 20}",
                      "{'num_leaves': 31, 'min_child_samples': 100}"],  # fmt: skip
            "val_loss": [2.0, 1.0, 0.5, 0.7],
            "rounds": [np.nan, np.nan, 120, 80],
        }
    )
    got = R.frozen_params(tuning)
    assert got["cox_ph"] == {"penalizer": 0.1}
    assert got["lgbm_log"] == {"num_leaves": 15, "min_child_samples": 20, "rounds": 120}


@pytest.mark.parametrize("name", ["cox_ph", "lgbm_log", "lgbm_hazard"])
def test_fixed_refit_reproduces_the_tuned_fit_on_the_same_data(name):
    """Frozen settings + the same training data must give the same predictions (the rehearsal
    check, in small)."""
    rng = np.random.default_rng(11)
    tr, lab_tr = _synthetic(600, rng)
    va, lab_va = _synthetic(200, rng, start="2023-01-02")
    base = load_restoration()
    cfg = base.model_copy(
        update={"linear": base.linear.model_copy(update={"penalizer_grid": [0.1]})}
    )
    cols = [R.PEAK_COLUMN, "x"]
    pcfg = _small_lgbm()
    tuned, tuning = R.fit(name, tr, lab_tr, va, lab_va, cols, cfg, pcfg)
    fixed = R.fit_fixed(name, tr, lab_tr, cols, cfg, pcfg, R.frozen_params(tuning)[name])
    for a, b in zip(tuned.predict(va), fixed.predict(va), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10)


def test_verdicts_side_by_side_flags_changes_and_reversals():
    k = {
        "model": ["a", "a", "b"],
        "reference": ["r", "r", "r"],
        "metric": ["mae", "mae_cust", "mae"],
    }
    v23 = ["model better", "model better", "reference better"]
    v24 = ["model better", "no clear difference", "model better"]
    val = pd.DataFrame({**k, "rel_pct": [-5, -3, 2], "verdict": v23})
    test = pd.DataFrame(
        {**k, "diff": [-1, 0.1, -0.5], "rel_pct": [-4, 1, -2], "lo": 0, "hi": 0,
         "model_better_pct": 50, "verdict": v24}
    )  # fmt: skip
    out = ft.verdicts_side_by_side(val, test)
    assert out["changed"].tolist() == [False, True, True]
    assert out["reversed"].tolist() == [False, False, True]


def test_refuses_to_rerun_once_the_result_exists(tmp_path, monkeypatch):
    from outage import paths

    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    (tmp_path / ft.RESULT).write_bytes(b"")
    with pytest.raises(SystemExit, match="has been run"):
        ft.main([])
