"""The lead-time rule, enforced in code: no non-forecast feature may change when data at or
after issue_time changes."""

import numpy as np
import pandas as pd

from outage.features import build as fb

RNG = np.random.default_rng(535)


def test_history_features_ignore_data_from_issue_time_on():
    vals = RNG.integers(0, 500, size=40_000).astype(float)
    vals[RNG.random(40_000) < 0.05] = np.nan
    issue = 36_000
    before = fb.history_features(vals, issue, customers=10_000)

    tampered = vals.copy()
    tampered[issue:] = 9_999_999  # the future: a giant outage
    after = fb.history_features(tampered, issue, customers=10_000)
    assert before == after or all(
        (np.isnan(before[k]) and np.isnan(after[k])) or before[k] == after[k] for k in before
    )

    # ...but they DO react to the past (the test would be vacuous otherwise)
    tampered[issue - 1] = 9_999_999
    changed = fb.history_features(tampered, issue, customers=10_000)
    assert changed["hist_now_frac"] != before["hist_now_frac"]


def test_history_before_the_series_starts_is_empty_not_wrapped():
    """A storm issued before Jan 1, 2019 gets a negative index; it must not wrap to the end."""
    vals = RNG.integers(1, 500, size=40_000).astype(float)
    out = fb.history_features(vals, -74, customers=10_000)
    assert out["hist_days_available"] == 0
    assert out["hist_missing_frac_365d"] == 1.0
    others = {
        k: v for k, v in out.items() if k not in ("hist_days_available", "hist_missing_frac_365d")
    }
    assert others and all(np.isnan(v) for v in others.values())  # nothing read from the series


def _weather(start="2020-08-01", hours=24 * 8):
    idx = pd.date_range(start, periods=hours, freq="h")
    cols = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "wind_gusts_10m",
            "surface_pressure", "soil_moisture_0_to_7cm"]  # fmt: skip
    return pd.DataFrame(RNG.random((hours, len(cols))) * 50, index=idx, columns=cols)


def test_pre_storm_weather_ignores_weather_from_issue_time_on():
    w = _weather()
    issue = pd.Timestamp("2020-08-04 13:00")
    fc_end = pd.Timestamp("2020-08-05 06:00")
    base = fb.weather_features(w, issue, fc_end)

    t = w.copy()
    t.loc[t.index >= issue] = 1e6
    tampered = fb.weather_features(t, issue, fc_end)
    pre = [k for k in base if k.startswith("pre_")]
    assert pre, "expected pre_* features"
    for k in pre:
        assert base[k] == tampered[k], k
    # the forecast group is SUPPOSED to see the storm
    assert tampered["fc_max_gust"] != base["fc_max_gust"]


def test_past_storm_features_only_use_storms_finished_before_issue():
    rows = pd.DataFrame(
        {"storm_id": ["S3"], "fips": ["34025"], "issue_time": [pd.Timestamp("2020-08-03 13:00")]}
    )
    past = pd.DataFrame(
        {
            "fips": ["34025", "34025", "34025"],
            "label_end": pd.to_datetime(
                ["2020-07-01 00:00", "2020-08-03 12:45", "2020-08-05 00:00"]
            ),
            "peak_frac": [0.10, 0.30, 0.90],  # the last one ends after issue_time: unknown
        }
    )
    got = fb.past_storm_features(rows, past).iloc[0]
    assert got["hist_n_storms_3y"] == 2
    assert got["hist_storm_peak_max_3y"] == 0.30


def test_feature_groups_are_cleanly_prefixed():
    """The pre-storm-only comparison model drops every fc_* column; nothing else may carry
    storm-time weather."""
    w = _weather()
    feats = fb.weather_features(w, pd.Timestamp("2020-08-04"), pd.Timestamp("2020-08-05"))
    assert all(k.startswith(("pre_", "fc_")) for k in feats)
