"""Splits are by storm, never by row, and the time split never trains on the future."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from outage import paths
from outage.config import SplitsCfg, load_splits
from outage.evaluation import splits as sp

needs_data = pytest.mark.skipif(not paths.PANEL.exists(), reason="run `make data` first")
RNG = np.random.default_rng(535)
YEARS = (2019, 2020, 2021, 2022, 2023, 2024)


def _panel(storms_per_year=12, years=YEARS) -> pd.DataFrame:
    """Synthetic panel: each storm hits 3-9 counties, labels end 1-5 days after issue.
    Includes one storm straddling each New Year (issued Dec 30, labels end Jan 3)."""
    rows = []
    for y in years:
        for i in range(storms_per_year):
            issue = pd.Timestamp(f"{y}-01-05") + pd.Timedelta(days=int(RNG.integers(0, 340)))
            if i == 0 and y < max(years):
                issue = pd.Timestamp(f"{y}-12-30")  # the boundary storm
            if i == 1:
                issue = pd.Timestamp(f"{y}-01-02")  # starts while last year's boundary storm runs
            sid = f"{issue:%Y%m%d}_{i:02d}"
            for f in RNG.choice(150, size=int(RNG.integers(3, 10)), replace=False):
                days = 4 if i == 0 else int(RNG.integers(1, 6))
                rows.append((sid, f"{34000 + f:05d}", issue, issue + pd.Timedelta(days=days)))
    # First event on Jan 1 of the first year -> issued (24h earlier) in the year before the study
    first = pd.Timestamp(f"{min(years) - 1}-12-31")
    for f in ("34001", "34003", "34005"):
        rows.append((f"{first:%Y%m%d}_99", f, first, first + pd.Timedelta(days=3)))
    p = pd.DataFrame(rows, columns=["storm_id", "fips", "issue_time", "label_end"])
    return p.sample(frac=1, random_state=0).reset_index(drop=True)  # rows in no particular order


def _storms(panel, idx):
    return set(panel["storm_id"].iloc[idx])


# --------------------------------------------------------------------------- time split
def test_time_split_blocks_follow_issue_year():
    p = _panel()
    s = sp.time_split(p)
    cfg = load_splits().time_split
    for name, years in [
        ("train", cfg.train_years),
        ("val", cfg.val_years),
        ("test", cfg.test_years),
    ]:
        idx = s.blocks()[name]
        assert len(idx) > 0
        allowed = set(years) | ({min(YEARS) - 1} if name == "train" else set())
        assert set(p["issue_time"].iloc[idx].dt.year) <= allowed


def test_storm_issued_before_the_first_study_year_joins_train():
    p = _panel()
    for final in (False, True):
        s = sp.time_split(p, final=final)
        assert "20181231_99" in _storms(p, s.train)
        assert s.unassigned_storms == ()
    cv_storms = set().union(*(_storms(p, f.test) for f in sp.grouped_cv(p)))
    assert "20181231_99" in cv_storms


def _accounted(p, s):
    in_blocks = sum(len(v) for v in s.blocks().values())
    return in_blocks + p["storm_id"].isin(s.purged_storms + s.unassigned_storms).sum()


def test_every_row_is_accounted_for():
    p = _panel()
    for final in (False, True):
        assert _accounted(p, sp.time_split(p, final=final)) == len(p)


def test_years_in_no_block_are_reported_not_silently_dropped():
    cfg = load_splits().model_copy(deep=True)
    cfg.time_split.train_years = [2019, 2020]  # 2021 and 2023 in no block
    cfg.time_split.val_years = [2022]
    p = _panel()
    s = sp.time_split(p, cfg=cfg)
    years = {int(sid[:4]) for sid in s.unassigned_storms}
    assert years == {2021, 2023}
    assert _accounted(p, s) == len(p)


def test_no_storm_in_two_blocks():
    p = _panel()
    s = sp.time_split(p)
    assert not _storms(p, s.train) & _storms(p, s.val)
    assert not _storms(p, s.train) & _storms(p, s.test)
    assert not _storms(p, s.val) & _storms(p, s.test)


def test_training_labels_end_before_the_predicted_period_starts():
    p = _panel()
    s = sp.time_split(p)
    assert p["label_end"].iloc[s.train].max() <= p["issue_time"].iloc[s.val].min()
    assert p["label_end"].iloc[s.val].max() <= p["issue_time"].iloc[s.test].min()
    f = sp.time_split(p, final=True)
    assert p["label_end"].iloc[f.train].max() <= p["issue_time"].iloc[f.test].min()


def test_new_year_storms_are_purged_from_the_earlier_block():
    p = _panel()
    s = sp.time_split(p)
    assert "20221230_00" in s.purged_storms  # would leak into val (2023)
    assert "20231230_00" in s.purged_storms  # would leak into test (2024)
    assert "20201230_00" not in s.purged_storms  # train -> train boundary: nothing to protect
    kept = _storms(p, np.concatenate([s.train, s.val, s.test]))
    assert kept.isdisjoint(s.purged_storms)
    # every row is accounted for: in a block, or in a purged storm
    n_purged_rows = p["storm_id"].isin(s.purged_storms).sum()
    assert len(s.train) + len(s.val) + len(s.test) + n_purged_rows == len(p)


def test_purge_can_be_switched_off():
    cfg = load_splits().model_copy(deep=True)
    cfg.time_split.purge_across_boundary = False
    s = sp.time_split(_panel(), cfg=cfg)
    assert s.purged_storms == ()


def test_final_split_merges_train_and_val_and_keeps_test():
    p = _panel()
    dev, fin = sp.time_split(p), sp.time_split(p, final=True)
    assert len(fin.val) == 0
    assert np.array_equal(np.sort(fin.test), np.sort(dev.test))
    assert _storms(p, dev.train) | _storms(p, dev.val) <= _storms(p, fin.train)
    assert "20221230_00" in _storms(p, fin.train)  # no longer at a boundary
    assert "20231230_00" not in _storms(p, fin.train)  # still runs into the test year


def test_indices_are_positional_on_shuffled_panels():
    p = _panel().sample(frac=1, random_state=1)  # non-default index labels
    s = sp.time_split(p)
    assert set(p["issue_time"].iloc[s.test].dt.year) == {2024}


def test_timezone_aware_timestamps_work():
    p = _panel()
    p["issue_time"] = p["issue_time"].dt.tz_localize("UTC")
    p["label_end"] = p["label_end"].dt.tz_localize("UTC")
    assert "20231230_00" in sp.time_split(p).purged_storms


# --------------------------------------------------------------------------- grouped CV
def test_grouped_cv_never_splits_a_storm_and_covers_each_once():
    p = _panel()
    folds = sp.grouped_cv(p)
    assert len(folds) == load_splits().grouped_cv.n_splits
    tested = [_storms(p, f.test) for f in folds]
    for f, t in zip(folds, tested, strict=True):
        assert not _storms(p, f.train) & t
    union = set().union(*tested)
    assert sum(len(t) for t in tested) == len(union)  # each storm tested exactly once


def test_grouped_cv_never_touches_the_test_year():
    p = _panel()
    for f in sp.grouped_cv(p):
        idx = np.concatenate([f.train, f.test])
        assert 2024 not in set(p["issue_time"].iloc[idx].dt.year)
        assert p["label_end"].iloc[idx].max() <= pd.Timestamp("2024-01-01")


# --------------------------------------------------------------------------- guards
def test_row_level_split_is_rejected():
    p = _panel()
    rows = np.arange(len(p))
    with pytest.raises(ValueError, match="never be split"):
        sp.assert_storm_disjoint(p, rows[::2], rows[1::2])


def test_storm_with_two_issue_times_is_rejected():
    p = _panel()  # every storm has >= 3 rows, so shifting one row creates a conflict
    p.loc[p.index[0], "issue_time"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="more than one issue_time"):
        sp.storm_table(p)


@pytest.mark.parametrize(
    "years",
    [
        {"train_years": [2019, 2020], "val_years": [2020], "test_years": [2024]},  # overlap
        {"train_years": [2019, 2024], "val_years": [2023], "test_years": [2022]},  # out of order
    ],
)
def test_config_rejects_bad_year_blocks(years):
    with pytest.raises(ValidationError):
        SplitsCfg(time_split=years, grouped_cv={"n_splits": 5})


# --------------------------------------------------------------------------- real data
@needs_data
def test_real_panel_split():
    p = pd.read_parquet(paths.PANEL)
    s = sp.time_split(p)
    assert set(p["issue_time"].iloc[s.test].dt.year) == {2024}
    assert set(p["issue_time"].iloc[s.val].dt.year) == {2023}
    assert p["label_end"].iloc[s.train].max() <= p["issue_time"].iloc[s.val].min()
    assert len(s.purged_storms) < 0.02 * p["storm_id"].nunique()  # the purge is a trim, not a cut
    assert s.unassigned_storms == ()
    assert _accounted(p, s) == len(p)
    for f in sp.grouped_cv(p):
        assert not _storms(p, f.train) & _storms(p, f.test)
