"""Baselines: climatology uses training storms only; persistence only uses outcomes known at
issue time (label window ended strictly before it)."""

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.config import load_baselines
from outage.models.naive import Climatology, Persistence, evaluate, make_baselines

needs_data = pytest.mark.skipif(not paths.PANEL.exists(), reason="run `make data` first")
T0 = pd.Timestamp("2020-01-01")


def _row(sid, fips, day, peak, end_days=5):
    issue = T0 + pd.Timedelta(days=day)
    return {
        "storm_id": sid,
        "fips": fips,
        "state_fips": fips[:2],
        "issue_time": issue,
        "label_end": issue + pd.Timedelta(days=end_days),
        "peak_frac": peak,
    }


# --------------------------------------------------------------------------- climatology
def test_climatology_uses_county_value_when_enough_storms_else_state():
    train = pd.DataFrame(
        [_row(f"s{i}", "34001", 10 * i, 0.10) for i in range(5)]  # 5 storms: own value
        + [_row(f"t{i}", "34003", 10 * i, 0.50) for i in range(2)]  # 2 storms: state value
    )
    ev = pd.DataFrame([_row("x", "34001", 999, 0), _row("y", "34003", 999, 0)])
    for stat, state_val in [("mean", (5 * 0.10 + 2 * 0.50) / 7), ("median", 0.10)]:
        pred = Climatology(stat, min_storms=5).fit(train).predict(ev)
        assert pred[0] == pytest.approx(0.10)
        assert pred[1] == pytest.approx(state_val)


def test_climatology_unseen_state_uses_overall_value():
    train = pd.DataFrame([_row(f"s{i}", "34001", i, 0.2) for i in range(5)])
    pred = Climatology("mean").fit(train).predict(pd.DataFrame([_row("x", "42001", 0, 0)]))
    assert pred[0] == pytest.approx(0.2)


def test_climatology_ignores_rows_it_was_not_fit_on():
    train = pd.DataFrame([_row(f"s{i}", "34001", i, 0.2) for i in range(6)])
    ev = pd.DataFrame([_row("x", "34001", 99, 0.9)])
    a = Climatology().fit(train).predict(ev)
    ev["peak_frac"] = 0.0
    assert np.array_equal(a, Climatology().fit(train).predict(ev))


# --------------------------------------------------------------------------- persistence
def _history():
    #       storm  county   issue day  peak   label window ends day+5
    return pd.DataFrame(
        [
            _row("a", "34001", 0, 0.10),  # ends day 5
            _row("b", "34001", 20, 0.30),  # ends day 25
            _row("c", "34001", 22, 0.90),  # ends day 27: still running at day 26
            _row("d", "34003", 0, 0.40),
        ]
    )


def test_persistence_takes_the_last_storm_that_had_ended():
    h = _history()
    ev = pd.DataFrame(
        [
            _row("q", "34001", 26, 0),  # b ended (25), c not yet (27) -> b
            _row("r", "34001", 27, 0),  # c ends exactly at 27: not strictly before -> b
            _row("s", "34001", 28, 0),  # -> c
            _row("t", "34001", 3, 0),  # nothing ended yet -> fallback
            _row("u", "36001", 50, 0),  # county with no history -> fallback
        ]
    )
    fb = Climatology("mean", min_storms=1)
    m = Persistence(fb).fit(h, history=h)
    pred = m.predict(ev)
    assert pred[:3] == pytest.approx([0.30, 0.30, 0.90])
    assert pred[3] == pytest.approx(fb.predict(ev.iloc[[3]])[0])
    assert list(m.used_fallback_) == [False, False, False, True, True]


def test_persistence_never_sees_labels_from_issue_time_on():
    h = _history()
    ev = pd.DataFrame([_row("q", "34001", 26, 0)])
    base = Persistence(Climatology(min_storms=1)).fit(h.iloc[:2], history=h).predict(ev)
    tampered = h.copy()
    late = tampered["label_end"] >= ev["issue_time"].iloc[0]
    tampered.loc[late, "peak_frac"] = 0.999  # storm c (and anything later) changes outcome
    again = Persistence(Climatology(min_storms=1)).fit(h.iloc[:2], history=tampered).predict(ev)
    assert np.array_equal(base, again)
    # ...but it does react to a label that was known (the test would be vacuous otherwise)
    tampered.loc[tampered["storm_id"] == "b", "peak_frac"] = 0.555
    changed = Persistence(Climatology(min_storms=1)).fit(h.iloc[:2], history=tampered).predict(ev)
    assert changed[0] == pytest.approx(0.555)


def test_a_storm_is_never_its_own_persistence_forecast():
    h = _history()
    pred = Persistence(Climatology(min_storms=1)).fit(h, history=h).predict(h)
    assert pred[1] == pytest.approx(0.10)  # b -> a, not b itself
    assert pred[2] == pytest.approx(0.10)  # c issued day 22: b (ends 25) not over yet -> a


def test_row_order_does_not_matter():
    h = _history()
    ev = pd.DataFrame([_row("q", "34001", 26, 0), _row("s", "34001", 28, 0)])
    m = Persistence(Climatology(min_storms=1)).fit(h, history=h.sample(frac=1, random_state=3))
    assert m.predict(ev) == pytest.approx(m.predict(ev.iloc[::-1])[::-1])


def test_config_builds_both_climatologies_and_persistence():
    names = [m.name for m in make_baselines()]
    stats = load_baselines().climatology.stats
    assert names == [f"climatology_{s}" for s in stats] + ["persistence"]


# --------------------------------------------------------------------------- real data
@needs_data
def test_real_panel_baselines():
    res = evaluate(pd.read_parquet(paths.PANEL))
    assert set(res["eval_block"]) == {"val"}
    assert (res["n"] == res["n"].iloc[0]).all()
    assert res[["mae", "rmse", "mae_top_decile"]].notna().all().all()
    assert (res["mae"] > 0).all()
