"""One-time 2024 test of the Phase 3 forecasts: the LightGBM refit with frozen settings on a
synthetic panel, scoring and the 2023-vs-2024 table, the stale-config guard, the one-run guard,
and that the scoring process loads neither LightGBM nor PyTorch. The CNN refit is tested in
tests/torch/ (PyTorch runs in its own test process)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from outage import paths
from outage.config import LgbmQuantileCfg, load_evaluation, load_lgbm_quantile
from outage.evaluation import final_test_dist as ft
from outage.evaluation.splits import time_split
from outage.features.grids import CHANNELS
from outage.models import quantile as qm

TAUS = list(load_lgbm_quantile().quantiles)
SETTINGS = pd.DataFrame(
    {"feature_set": ["full"], "transform": ["log"], "num_leaves": [7], "min_child_samples": [10]}
).set_index(["feature_set", "transform"])


def _qcfg() -> LgbmQuantileCfg:
    d = load_lgbm_quantile().model_dump()
    d.update(seeds=[535, 536], max_rounds=50)
    return LgbmQuantileCfg(**d)


def synthetic_panel():
    from test_lgbm_point import _panel

    return _panel(storms_per_year=15, counties=8, seed=5)


def synthetic_grids(p):
    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (len(p), len(CHANNELS), 9, 9)).astype("float32")
    X[:, 2:6] = np.abs(X[:, 2:6])
    return {"X": X, "coverage": np.ones(len(p)), "channels": np.array(CHANNELS),
            "storm_id": p["storm_id"].to_numpy(), "fips": p["fips"].to_numpy()}  # fmt: skip


def fake_cnn_part(p):
    """Stand-in for the CNN refit's output (the real one needs PyTorch: tests/torch/)."""
    test = p.iloc[time_split(p, final=True).test]
    base = test[["storm_id", "fips", "issue_time", "peak_frac"]].reset_index(drop=True)
    qs = np.quantile(test["peak_frac"], TAUS)
    names = [f"{v}_full_log_qavg{s}" for v in ("cnn", "mlp") for s in ("", "_cp")]
    return ft.quantile_frame(base, {n: np.tile(qs * (1 + 0.1 * i), (len(base), 1))
                                    for i, n in enumerate(names)}, TAUS)  # fmt: skip


@pytest.fixture(scope="module")
def synthetic():
    p = synthetic_panel()
    return p, synthetic_grids(p), None


@pytest.fixture(scope="module")
def parts(synthetic):
    p, grids, ccfg = synthetic
    mp = pytest.MonkeyPatch()
    settings = SETTINGS
    mp.setattr(qm, "tree_settings", lambda: settings)
    rounds = {s: {t: 20 for t in TAUS} for s in (535, 536)}
    lg, lg_shifts = ft.lgbm_part(p, rounds, "log", _qcfg())
    mp.undo()
    return {"lgbm": lg, "cnn": fake_cnn_part(p)}, lg_shifts


def check_part(df, p, names):
    """Every 2024 row, in panel order, with finite ordered quantiles in [0, 1]."""
    test = p.iloc[time_split(p, final=True).test]
    assert df["storm_id"].tolist() == test["storm_id"].tolist()
    assert df["storm_id"].str[:4].eq("2024").all()
    for n in names:
        Q = df[[qm.col(n, t) for t in TAUS]].to_numpy()
        assert np.isfinite(Q).all() and ((Q >= 0) & (Q <= 1)).all()
        assert (np.diff(Q, axis=1) >= 0).all()


def test_lgbm_part_predicts_every_2024_row_with_ordered_quantiles(synthetic, parts):
    p, _, _ = synthetic
    pp, shifts = parts
    check_part(pp["lgbm"], p, ["lgbmq_full_log_qavg", "lgbmq_full_log_qavg_cp"])
    assert set(shifts["model"]) == {"lgbmq_full_log_qavg"} and set(shifts["scale"]) == {"log"}


def test_conformal_shifts_come_from_2019_2023_only(synthetic, parts):
    """The shift is fitted on out-of-fold training rows: changing 2024 outcomes changes nothing."""
    p, _, _ = synthetic
    q = p.copy()
    te = time_split(q, final=True).test
    q.loc[q.index[te], "peak_frac"] = 0.99
    mp = pytest.MonkeyPatch()
    settings = SETTINGS
    mp.setattr(qm, "tree_settings", lambda: settings)
    rounds = {s: {t: 20 for t in TAUS} for s in (535, 536)}
    _, s2 = ft.lgbm_part(q, rounds, "log", _qcfg())
    mp.undo()
    s1 = parts[1]
    assert np.allclose(s1["shift"].to_numpy(), s2["shift"].to_numpy())


def _write_inputs(root, p, parts):
    """The Phase 2/3 result files the scoring step reads, for the synthetic panel."""
    split = time_split(p)
    val = p.iloc[split.val]
    vk = val[["storm_id", "fips", "issue_time", "peak_frac"]].reset_index(drop=True)
    y = vk["peak_frac"].to_numpy()
    qs = np.quantile(y, TAUS)
    point_v = vk.assign(lgbm_full_log=np.median(y), lgbm_full_raw=y.mean())
    point_v.to_parquet(root / "predictions_val.parquet")

    def qframe(names, scale=1.0):
        return pd.concat([vk, pd.DataFrame({qm.col(n, t): qs[j] * scale + 0 * y for n in names
                                            for j, t in enumerate(TAUS)})], axis=1)  # fmt: skip

    qframe(["climatology_dist"], 1.3).to_parquet(root / "quantile_predictions_val.parquet")
    qframe(["lgbmq_full_log_qavg", "lgbmq_full_log_qavg_cp"]).to_parquet(
        root / "quantile_ensemble_predictions_val.parquet"
    )
    qframe([f"{v}_full_log_qavg{s}" for v in ("cnn", "mlp") for s in ("", "_cp")], 0.9).to_parquet(
        root / "cnn_predictions_val.parquet"
    )
    test = p.iloc[time_split(p, final=True).test]
    tk = test[["storm_id", "fips", "issue_time", "peak_frac"]].reset_index(drop=True)
    yt = tk["peak_frac"].to_numpy()
    tk.assign(lgbm_full_log=np.median(yt), lgbm_full_raw=yt.mean()).to_parquet(
        root / "predictions_test.parquet"
    )


def test_evaluate_scores_every_forecast_and_pairs_2023_with_2024(tmp_path, monkeypatch, synthetic,
                                                                 parts):  # fmt: skip
    p, _, _ = synthetic
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    _write_inputs(tmp_path, p, parts[0])
    test, summary, calib, ci, cmp, diffs = ft.evaluate(p, parts[0])
    models = set(summary["model"])
    assert "climatology_dist" in models and "cnn_full_log_qavg_cp" in models
    assert len(models) == 7
    pairs = load_evaluation().final_dist_comparisons
    assert len(diffs) == 2 * len(pairs)  # crps and crps_top_decile
    assert len(cmp) == 2 * len(pairs)
    assert set(cmp["holds"]) <= {"same", "changed", "REVERSED"}
    assert set(ci["model"]) == {n for n in models if n.endswith("_cp")} | {"climatology_dist"}
    assert test["storm_id"].str[:4].eq("2024").all()
    # climatology_dist is refitted on 2019-2023: its 2024 median is each county's training median
    train = p.iloc[time_split(p, final=True).train]
    f0 = test["fips"].iloc[0]
    med = np.quantile(train.loc[train["fips"] == f0, "peak_frac"], 0.5)
    assert test[qm.col("climatology_dist", 0.5)].iloc[0] == pytest.approx(med)


def test_misaligned_point_predictions_are_refused(tmp_path, monkeypatch, synthetic, parts):
    p, _, _ = synthetic
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    _write_inputs(tmp_path, p, parts[0])
    f = tmp_path / "predictions_test.parquet"
    pd.read_parquet(f).iloc[::-1].to_parquet(f)
    with pytest.raises(RuntimeError, match="not aligned"):
        ft.evaluate(p, parts[0])


def test_stale_frozen_files_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    for f in ("quantile_val", "quantile_rounds_val", "conformal_shifts_val"):
        pd.DataFrame({"config_hash": ["old"]}).to_parquet(tmp_path / f"{f}.parquet")
    with pytest.raises(RuntimeError, match="rerun `make quantile`"):
        ft.frozen_lgbm()
    (tmp_path / "quantile_rounds_val.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="make quantile"):
        ft.frozen_lgbm()


def test_the_test_runs_once(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    (tmp_path / ft.RESULT).write_text("x")
    with pytest.raises(SystemExit, match="has been run"):
        ft.main([])


def test_scoring_process_loads_no_lightgbm_or_torch():
    code = (
        "import sys, outage.evaluation.final_test_dist as f, outage.viz.calibration;"
        "print(sorted(m for m in ('lightgbm', 'torch', 'sklearn') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
