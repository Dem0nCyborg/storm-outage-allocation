"""Feature selection: by prefix, minus a logged drop list; labels and keys can never get in."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from outage import paths
from outage.config import FeaturesCfg, load_features, load_targets
from outage.features import tabular as tb

needs_data = pytest.mark.skipif(not paths.PANEL.exists(), reason="run `make data` first")

# What the models see. Pinned on purpose: changing a feature set should be a visible decision
# (edit config/features.yaml + this list + docs/decisions.md), never a side effect.
PRE_STORM = [
    "county_lat", "county_lon", "county_land_km2", "county_customers_per_km2",
    "county_log_customers",
    "hist_mean_frac_365d", "hist_p99_frac_365d", "hist_daily_max_std_365d", "hist_now_frac",
    "hist_max_frac_24h",
    "hist_n_storms_3y", "hist_storm_peak_mean_3y", "hist_storm_peak_max_3y",
    "pre_pressure_change_24h", "pre_max_gust_24h", "pre_precip_72h", "pre_snow_72h",
    "pre_temp_last", "pre_soil_moisture_last",
    "cal_month", "cal_doy_sin", "cal_doy_cos", "cal_hour",
]  # fmt: skip
FORECAST = [
    "fc_max_gust", "fc_max_wind", "fc_mean_wind", "fc_hours_gust_ge_35kt",
    "fc_hours_gust_ge_50kt", "fc_total_precip", "fc_max_precip_1h", "fc_total_snow",
    "fc_freezing_precip", "fc_min_temp", "fc_pressure_drop", "fc_soil_moisture_max",
]  # fmt: skip
FULL = PRE_STORM + FORECAST
DROPPED = [
    "hist_days_available", "pre_pressure_last", "pre_weather_hours",
    "fc_min_pressure", "fc_weather_hours", "cal_year",
    "fc_duration_h", "fc_storm_type",  # NOAA-derived, dropped 2026-11-02
    "hist_missing_frac_365d",  # coverage artifact, a year marker in 2023, dropped 2026-11-02
]  # fmt: skip


def _cfg_with_storm_type():
    """The real config with fc_storm_type switched back on as a categorical feature, to keep
    testing the fixed-level machinery that make_X provides."""
    cfg = load_features().model_copy(deep=True)
    del cfg.drop["fc_storm_type"]
    cfg.categorical = ["fc_storm_type"]
    return cfg


def _full_with_storm_type(columns):
    return tb.feature_set(columns, "full", cfg=_cfg_with_storm_type())


def _panel(n=40, seed=535) -> pd.DataFrame:
    """Synthetic panel with the real panel's columns (panel.py: keys + meta + features + labels)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.random((n, len(FULL) + len(DROPPED))), columns=FULL + DROPPED)
    df["fc_storm_type"] = rng.choice(["Thunderstorm Wind", "Winter Storm", "Ice Storm"], n)
    df["fc_storm_type"] = df["fc_storm_type"].astype("category")
    for c in tb.KEY_COLS:
        df[c] = [f"{c}_{i}" for i in range(n)]
    for c in tb.META_COLS + tb.LABEL_COLS:
        df[c] = rng.random(n)
    df["dominant_type"] = "x"  # an unprefixed helper column: must be ignored
    return df


# --------------------------------------------------------------------------- selection
def test_feature_sets_are_exactly_the_pinned_lists():
    p = _panel()
    full, pre = tb.feature_set(p.columns, "full"), tb.feature_set(p.columns, "pre_storm")
    assert sorted(full.columns) == sorted(FULL)
    assert sorted(pre.columns) == sorted(PRE_STORM)
    assert sorted(full.dropped) == sorted(DROPPED)
    assert len(full) == 35 and len(pre) == 23
    assert full.categorical == ()


def test_a_set_can_exclude_single_columns():
    cfg = load_features().model_copy(deep=True)
    cfg.sets["ablation"] = cfg.sets["full"].model_copy(update={"exclude_columns": ["fc_max_gust"]})
    p = _panel()
    cols = tb.feature_set(p.columns, "ablation", cfg=cfg).columns
    assert sorted(cols) == sorted(set(FULL) - {"fc_max_gust"})


def test_pre_storm_is_full_without_the_forecast_group():
    p = _panel()
    full, pre = tb.feature_set(p.columns, "full"), tb.feature_set(p.columns, "pre_storm")
    assert set(pre.columns) == {c for c in full.columns if not c.startswith("fc_")}
    assert pre.categorical == ()
    assert _full_with_storm_type(p.columns).categorical == ("fc_storm_type",)


def test_no_key_meta_or_label_column_is_ever_a_feature():
    p = _panel()
    for name in load_features().sets:
        assert not set(tb.feature_set(p.columns, name).columns) & tb.NEVER_FEATURES


def test_a_prefix_that_would_select_a_label_is_rejected():
    cfg = load_features().model_copy(deep=True)
    cfg.prefixes.append("peak_")
    with pytest.raises(ValueError, match="label columns selected"):
        tb.feature_set(_panel().columns, "full", cfg=cfg)


def test_new_prefixed_columns_are_picked_up_and_others_ignored():
    p = _panel().assign(hist_new_thing=1.0, random_col=2.0)
    cols = tb.feature_set(p.columns, "full").columns
    assert "hist_new_thing" in cols
    assert "random_col" not in cols and "dominant_type" not in cols


def test_columns_keep_panel_order():
    p = _panel()
    cols = tb.feature_set(p.columns, "full").columns
    assert list(cols) == [c for c in p.columns if c in set(cols)]


def test_unknown_set_name_is_an_error():
    with pytest.raises(KeyError, match="unknown feature set"):
        tb.feature_set(_panel().columns, "everything")


# --------------------------------------------------------------------------- make_X
def test_storm_type_codes_are_identical_across_slices():
    """LightGBM sees integer codes. A test block with fewer storm types must not shift them."""
    p = _panel()
    fs = _full_with_storm_type(p.columns)
    a = tb.make_X(p[p["fc_storm_type"] == "Winter Storm"], fs)["fc_storm_type"]
    b = tb.make_X(p, fs)["fc_storm_type"]
    assert list(a.cat.categories) == list(b.cat.categories)
    assert list(a.cat.categories) == sorted(load_targets().storm_window.event_types)
    assert a.cat.codes.iloc[0] == b.cat.codes[p["fc_storm_type"] == "Winter Storm"].iloc[0]


def test_unknown_storm_type_is_an_error():
    p = _panel()
    p["fc_storm_type"] = p["fc_storm_type"].astype(str)
    p.loc[p.index[0], "fc_storm_type"] = "Sharknado"
    with pytest.raises(ValueError, match="Sharknado"):
        tb.make_X(p, _full_with_storm_type(p.columns))


def test_missing_storm_type_stays_missing():
    p = _panel()
    p["fc_storm_type"] = p["fc_storm_type"].astype(object)
    p.loc[p.index[0], "fc_storm_type"] = None
    X = tb.make_X(p, _full_with_storm_type(p.columns))
    assert X["fc_storm_type"].isna().sum() == 1


def test_non_numeric_feature_is_an_error():
    p = _panel().assign(hist_text="abc")
    with pytest.raises(TypeError, match="hist_text"):
        tb.make_X(p, tb.feature_set(p.columns, "full"))


def test_make_X_does_not_modify_the_panel():
    p = _panel()
    before = p["fc_storm_type"].copy()
    tb.make_X(p, _full_with_storm_type(p.columns))
    pd.testing.assert_series_equal(p["fc_storm_type"], before)


# --------------------------------------------------------------------------- config
@pytest.mark.parametrize(
    "bad",
    [
        {"sets": {"x": {"exclude_prefixes": ["wx_"]}}},  # excludes an unknown prefix
        {"sets": {"x": {"exclude_columns": ["peak_frac"]}}},  # set excludes a non-feature column
        {"drop": {"peak_frac": "label"}},  # drop entry without a feature prefix
        {"categorical": ["cal_year"]},  # both dropped and categorical
    ],
)
def test_config_rejects_inconsistent_settings(bad):
    good = load_features().model_dump()
    with pytest.raises(ValidationError):
        FeaturesCfg(**(good | bad))


def test_never_features_match_the_panel_builder():
    panel_mod = pytest.importorskip("outage.data.panel")
    assert set(tb.LABEL_COLS) == set(panel_mod.LABEL_COLS)


# --------------------------------------------------------------------------- real data
@needs_data
def test_real_panel_feature_sets():
    p = pd.read_parquet(paths.PANEL)
    for name, expected in [("full", FULL), ("pre_storm", PRE_STORM)]:
        fs = tb.feature_set(p.columns, name)
        assert sorted(fs.columns) == sorted(expected)
        X = tb.make_X(p, fs)
        assert len(X) == len(p)
        all_missing = [c for c in X.columns if X[c].isna().all()]
        assert not all_missing, f"features with no values at all: {all_missing}"
    assert set(p.columns) >= set(FULL + DROPPED) | tb.NEVER_FEATURES
