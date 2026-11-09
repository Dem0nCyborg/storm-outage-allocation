"""Storm bootstrap: resamples whole storms, pairs the comparison, and is reproducible."""

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.config import load_evaluation
from outage.evaluation import bootstrap as bs

PRED = paths.METRICS_DIR / "predictions_val.parquet"
RNG = np.random.default_rng(535)


def _data(n_storms=120, per_storm=10):
    sid = np.repeat([f"s{i:03d}" for i in range(n_storms)], per_storm)
    storm_effect = np.repeat(RNG.lognormal(-4, 1.2, n_storms), per_storm)
    y = np.clip(storm_effect * RNG.lognormal(0, 0.3, len(sid)), 0, 1)
    good = y * RNG.lognormal(0, 0.1, len(y))  # close to the truth
    bad = np.full_like(y, np.median(y))  # constant guess
    return sid, y, {"good": good, "bad": bad, "bad_copy": bad.copy()}


def test_resample_keeps_whole_storms():
    sid = np.array(["a", "a", "a", "b", "c", "c"])
    groups = bs.storm_groups(sid)
    sizes = {sid[g[0]]: len(g) for g in groups}
    for _ in range(50):
        idx = bs.resample(groups, np.random.default_rng(_))
        counts = pd.Series(sid[idx]).value_counts()
        assert all(counts[s] % sizes[s] == 0 for s in counts.index)  # never a partial storm
        assert len(set(idx) - set(range(len(sid)))) == 0


def test_clearly_better_model_is_detected():
    sid, y, p = _data()
    _, d = bs.bootstrap(sid, y, p, [("good", "bad")], n_resamples=300)
    assert (d["verdict"] == "model better").all()
    assert (d["model_better_pct"] == 100).all()
    assert (d["hi"] < 0).all()


def test_identical_models_have_zero_difference():
    sid, y, p = _data()
    _, d = bs.bootstrap(sid, y, p, [("bad", "bad_copy")], n_resamples=200)
    assert (d[["diff", "lo", "hi"]] == 0).all().all()
    assert (d["verdict"] == "no clear difference").all()


def test_intervals_contain_the_estimate_and_are_reproducible():
    sid, y, p = _data()
    m1, d1 = bs.bootstrap(sid, y, p, [("good", "bad")], n_resamples=300, seed=7)
    m2, d2 = bs.bootstrap(sid, y, p, [("good", "bad")], n_resamples=300, seed=7)
    pd.testing.assert_frame_equal(m1, m2)
    pd.testing.assert_frame_equal(d1, d2)
    assert ((m1["lo"] <= m1["estimate"]) & (m1["estimate"] <= m1["hi"])).all()


def test_storm_resampling_gives_wider_intervals_than_row_resampling():
    """With a strong storm effect, treating rows as independent would understate uncertainty."""
    sid, y, p = _data()
    storm, _ = bs.bootstrap(sid, y, p, [("good", "bad")], n_resamples=400)
    rows, _ = bs.bootstrap(np.arange(len(y)), y, p, [("good", "bad")], n_resamples=400)
    width = lambda t: (t["hi"] - t["lo"]).to_numpy()  # noqa: E731
    assert (width(storm) > width(rows)).all()


def test_unknown_comparison_name_is_an_error():
    sid, y, p = _data()
    with pytest.raises(KeyError, match="nope"):
        bs.bootstrap(sid, y, p, [("good", "nope")], n_resamples=100)


def test_configured_comparisons_name_real_models():
    """Every name in evaluation.yaml must be a model the pipeline produces."""
    from outage.config import load_baselines, load_lgbm_point

    c = load_lgbm_point()
    lgbm = {f"lgbm_{f}_{t}" for f in c.feature_sets for t in c.transforms}
    base = {f"climatology_{s}" for s in load_baselines().climatology.stats} | {"persistence"}
    names = {n for pair in load_evaluation().comparisons for n in pair}
    assert names <= lgbm | base, names - (lgbm | base)


@pytest.mark.skipif(not PRED.exists(), reason="run `python -m outage.models.lgbm_point` first")
def test_real_predictions_bootstrap():
    cfg = load_evaluation().model_copy(deep=True)
    cfg.bootstrap.n_resamples = 200  # quick
    pred = pd.read_parquet(PRED)
    models, diffs = bs.run(pred, cfg=cfg)
    assert len(diffs) == 3 * len(cfg.comparisons)
    assert diffs[["diff", "lo", "hi"]].notna().all().all()
    assert ((models["lo"] <= models["estimate"]) & (models["estimate"] <= models["hi"])).all()
