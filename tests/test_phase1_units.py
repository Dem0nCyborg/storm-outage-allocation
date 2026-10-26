"""Phase 1 unit tests on synthetic inputs (no data needed)."""

import numpy as np
import pandas as pd
import pytest

from outage.data import noaa, storm_windows
from outage.data.labels import RestorationRule, longest_flat_run, window_labels

# ---------------------------------------------------------------- NOAA parsing


def test_tz_offset_and_utc_conversion():
    assert noaa.tz_offset_hours("EST-5") == -5
    assert noaa.tz_offset_hours("CST-6") == -6
    with pytest.raises(ValueError):
        noaa.tz_offset_hours("Eastern")
    utc = noaa.to_utc(pd.Series(["04-AUG-20 13:05:00"]), pd.Series(["EST-5"]))
    assert utc.iloc[0] == pd.Timestamp("2020-08-04 18:05:00")


def test_parse_damage():
    got = noaa.parse_damage(pd.Series(["10.00K", "1.5M", "0.00K", "", None, "2B"]))
    assert got.iloc[0] == 10_000
    assert got.iloc[1] == 1_500_000
    assert got.iloc[2] == 0
    assert np.isnan(got.iloc[3]) and np.isnan(got.iloc[4])
    assert got.iloc[5] == 2e9


def test_zone_matching_by_name():
    counties = pd.DataFrame(
        {"fips": ["34003", "34025", "36047"], "state_fips": ["34", "34", "36"],
         "name": ["Bergen", "Monmouth", "Kings"]}  # fmt: skip
    )
    zones = pd.DataFrame(
        {"state_fips": ["34", "34", "36"], "zone": ["104", "014", "075"],
         "zone_name": ["EASTERN BERGEN", "EASTERN MONMOUTH", "KINGS (BROOKLYN)"]}  # fmt: skip
    )
    assert noaa.match_zones(zones, counties)["fips"].tolist() == ["34003", "34025", "36047"]
    bad = pd.DataFrame({"state_fips": ["34"], "zone": ["999"], "zone_name": ["ATLANTIS"]})
    with pytest.raises(ValueError):
        noaa.match_zones(bad, counties)


# ---------------------------------------------------------------- storm clustering


def _events(rows):
    df = pd.DataFrame(rows, columns=["event_id", "fips", "begin_utc", "end_utc"])
    df["begin_utc"] = pd.to_datetime(df["begin_utc"])
    df["end_utc"] = pd.to_datetime(df["end_utc"])
    return df.sort_values(["begin_utc", "event_id"]).reset_index(drop=True)


NBRS = {"A": {"B"}, "B": {"A", "C"}, "C": {"B"}, "Z": set()}


def test_cluster_joins_near_adjacent_and_splits_far():
    ev = _events(
        [
            (1, "A", "2020-01-01 00:00", "2020-01-01 01:00"),
            (2, "B", "2020-01-01 05:00", "2020-01-01 06:00"),  # adjacent, 4h later -> same
            (3, "Z", "2020-01-01 05:00", "2020-01-01 06:00"),  # not adjacent -> separate
            (4, "C", "2020-01-03 00:00", "2020-01-03 01:00"),  # adjacent to B but 42h later
        ]
    )
    lab = storm_windows.cluster_events(ev, NBRS, max_gap_h=12)
    assert lab[0] == lab[1]
    assert lab[2] != lab[0]
    assert lab[3] != lab[1]


def test_long_cluster_is_split_at_largest_gap():
    # Events ~10h apart in one county chain into an 81h cluster; the largest gap is 30.5h -> 41h
    t = pd.Timestamp("2020-07-01")
    rows = []
    for i, h in enumerate([0, 10, 20, 30, 41, 51, 61, 71, 81]):
        s = t + pd.Timedelta(hours=h)
        rows.append((i, "A", str(s), str(s + pd.Timedelta(minutes=30))))
    ev = _events(rows)
    lab = storm_windows.cluster_events(ev, NBRS, max_gap_h=12)
    assert len(set(lab)) == 1  # chained into one 81h cluster
    split = storm_windows.split_long_clusters(ev, lab, max_span_h=72)
    assert len(set(split)) == 2
    assert split[3] != split[4]  # cut at the 10.5h gap between hour 30.5 and 41 (the largest)


# ---------------------------------------------------------------- labels

RULE = RestorationRule(end_frac=0.05, censor_hours=168, min_peak_frac=0.01,
                       min_peak_customers=100, stale_hours=12)  # fmt: skip


def _series(n=2000):
    return np.zeros(n, dtype=float)


def test_peak_and_restoration():
    v = _series()
    v[100:140] = np.linspace(0, 1000, 40)  # ramp to ~1000 at slot 139
    v[140:180] = np.linspace(1000, 0, 40)  # restore linearly
    lab = window_labels(v, 90, 600, 300, 80, customers=10_000, rule=RULE)
    assert lab["peak_customers_out"] == 1000
    assert lab["has_restoration_label"]
    peak_slot = 139  # first slot reaching 1000
    first = peak_slot + int(np.argmax(v[peak_slot:] <= 50))
    assert lab["restoration_hours"] == (first - peak_slot) / 4
    assert not lab["restoration_censored"]
    assert not lab["restoration_stale"]


def test_peak_search_window_ignores_later_events():
    v = _series()
    v[100] = 500
    v[400] = 5000  # an unrelated later event, after the peak search window
    lab = window_labels(v, 90, 600, 200, 80, customers=10_000, rule=RULE)
    assert lab["peak_customers_out"] == 500


def test_no_restoration_label_for_small_peak():
    v = _series()
    v[100] = 50  # < 100 customers and < 1% of 10,000
    lab = window_labels(v, 90, 600, 300, 80, customers=10_000, rule=RULE)
    assert not lab["has_restoration_label"]
    assert np.isnan(lab["restoration_hours"])


def test_censoring_and_stale_feed():
    v = _series(2000)
    v[100:] = 800  # never restored, frozen
    v[100] = 1000
    lab = window_labels(v, 90, 600, 300, 80, customers=10_000, rule=RULE)
    assert lab["restoration_censored"]
    assert lab["restoration_hours"] == 168
    assert lab["restoration_stale"]


def test_missing_values_are_not_zero():
    v = _series()
    v[90:400] = np.nan
    lab = window_labels(v, 90, 600, 300, 80, customers=10_000, rule=RULE)
    assert lab["all_missing"]
    assert np.isnan(lab["peak_customers_out"])
    # NaN never counts as "restored"
    v = _series()
    v[100] = 1000
    v[101:500] = np.nan
    v[500] = 0
    lab = window_labels(v, 90, 600, 300, 80, customers=10_000, rule=RULE)
    assert lab["restoration_hours"] == (500 - 100) / 4


def test_longest_flat_run():
    assert longest_flat_run(np.array([0, 5, 5, 5, 0, 7, 7])) == 3
    assert longest_flat_run(np.array([0, 0, 0])) == 0
    assert longest_flat_run(np.array([np.nan, 3, 3, np.nan, 3])) == 2


def test_shared_peak_goes_to_one_storm():
    from outage.data.coverage import shared_peak_losers

    t = pd.Timestamp("2020-11-30 18:00")
    df = pd.DataFrame(
        {
            "storm_id": ["early", "late_buffer", "late_footprint", "other_county"],
            "fips": ["34025", "34025", "34025", "34029"],
            "peak_time": [t, t, t, t],
            "peak_customers_out": [15_531, 15_531, 15_531, 900],
            "in_footprint": [True, False, True, True],
            "first_event_utc": pd.to_datetime(
                ["2020-11-30 10:00", "2020-11-30 16:00", "2020-11-30 15:00", "2020-11-30 10:00"]
            ),
        }
    )
    # footprint beats buffer; among footprint storms the latest one started before the peak wins
    assert shared_peak_losers(df).tolist() == [True, True, False, False]
