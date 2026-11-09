"""Robustness variants: they change exactly what they say, baselines follow the variant's target,
and the agreement summary only calls a real reversal a reversal."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from outage import paths
from outage.config import EvaluationCfg, RobustnessVariantCfg, load_evaluation
from outage.evaluation import robustness as rb

needs_data = pytest.mark.skipif(not paths.PANEL.exists(), reason="run `make data` first")


def _panel():
    from test_lgbm_point import _panel as base

    p = base(storms_per_year=30, counties=8)
    rng = np.random.default_rng(3)
    p["peak_spiky"] = rng.random(len(p)) < 0.1
    p["peak_sustained_1h_frac"] = p["peak_frac"] * np.where(p["peak_spiky"], 0.2, 0.9)
    return p


def _quick():
    from test_lgbm_point import _small_cfg

    return _small_cfg()


def _ecfg(**over):
    d = load_evaluation().model_dump()
    d["bootstrap"]["n_resamples"] = 100
    d.update(over)
    return EvaluationCfg(**d)


# --------------------------------------------------------------------------- variants
def test_drop_rows_variant_removes_only_flagged_rows():
    p = _panel()
    v = RobustnessVariantCfg(name="x", drop_rows_where="peak_spiky")
    out = rb.variant_panel(p, v)
    assert len(out) == (~p["peak_spiky"]).sum()
    assert not out["peak_spiky"].any()


def test_variant_rejects_bad_columns():
    p = _panel()
    with pytest.raises(KeyError):
        rb.variant_panel(p, RobustnessVariantCfg(name="x", target="nope"))
    p.loc[p.index[0], "peak_sustained_1h_frac"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        rb.variant_panel(p, RobustnessVariantCfg(name="x", target="peak_sustained_1h_frac"))
    p["peak_spiky"] = p["peak_spiky"].astype(float)
    p.loc[p.index[0], "peak_spiky"] = np.nan
    with pytest.raises(ValueError, match="boolean"):
        rb.variant_panel(p, RobustnessVariantCfg(name="x", drop_rows_where="peak_spiky"))


def test_config_rejects_empty_or_duplicate_variants():
    with pytest.raises(ValidationError, match="changes nothing"):
        RobustnessVariantCfg(name="x")
    v = {"name": "a", "target": "peak_frac"}
    with pytest.raises(ValidationError, match="unique"):
        _ecfg(robustness=[v, v])
    with pytest.raises(ValidationError, match="unique"):
        _ecfg(robustness=[{**v, "name": "main"}])


def test_target_variant_scores_everything_on_the_new_target():
    p = _panel()
    v = RobustnessVariantCfg(name="s", target="peak_sustained_1h_frac")
    models, diffs = rb.run_variant(p, v, _quick(), _ecfg())
    assert set(diffs["target"]) == {"peak_sustained_1h_frac"}
    # climatology on the sustained target must equal climatology computed by hand
    from outage.evaluation.splits import time_split

    s = time_split(p)
    tr, va = p.iloc[s.train], p.iloc[s.val]
    clim = tr.groupby("fips")["peak_sustained_1h_frac"].mean()
    n = tr.groupby("fips").size()
    state = tr.groupby("state_fips")["peak_sustained_1h_frac"].mean()
    pred = np.where(
        va["fips"].map(n).fillna(0) >= 5, va["fips"].map(clim), va["state_fips"].map(state)
    )
    mae = np.abs(pred - va["peak_sustained_1h_frac"]).mean()
    got = models.query("model == 'climatology_mean' and metric == 'mae'")["estimate"].iloc[0]
    assert got == pytest.approx(mae)


def test_run_stacks_main_and_every_variant():
    p = _panel()
    ecfg = _ecfg(robustness=[{"name": "no_spiky", "drop_rows_where": "peak_spiky"}])
    _, diffs = rb.run(p, _quick(), ecfg)
    assert list(dict.fromkeys(diffs["variant"])) == ["main", "no_spiky"]
    sizes = diffs.groupby("variant")["n_val_rows"].first()
    assert sizes["no_spiky"] < sizes["main"]
    s = rb.summary(diffs)
    assert len(s) == 3 * len(ecfg.comparisons)
    assert set(s["agree"]) <= {"yes", "borderline", "NO"}


# --------------------------------------------------------------------------- agreement
@pytest.mark.parametrize(
    "verdicts, rel, expect",
    [
        (["model better"] * 3, [-5, -6, -4], "yes"),
        (["no clear difference"] * 3, [-1, 1, 0.5], "yes"),
        (["no clear difference", "model better", "model better"], [-2, -3, -3], "borderline"),
        (["model better", "reference better", "model better"], [-5, 4, -5], "NO"),
        (["model better", "no clear difference", "model better"], [-5, 1, -5], "NO"),
    ],
)
def test_agreement(verdicts, rel, expect):
    assert rb.agreement(pd.Series(verdicts), pd.Series(rel, dtype=float)) == expect


# --------------------------------------------------------------------------- real data
@needs_data
def test_real_variants_build():
    p = pd.read_parquet(paths.PANEL)
    for v in load_evaluation().robustness:
        out = rb.variant_panel(p, v)
        assert 0.8 * len(p) < len(out) <= len(p)
