"""CNN over weather patches: input scaling, non-crossing quantiles, training modes, and an
end-to-end run on a synthetic panel where part of the outage signal exists only in the patches
(so the CNN must beat the same network without them)."""

import numpy as np
import pandas as pd
import pytest
import torch

from outage import paths
from outage.config import CnnCfg, load_cnn
from outage.features.grids import CHANNELS
from outage.models import cnn
from outage.models import quantile as qm
from outage.models.lgbm_point import Transform

TAUS = [0.1, 0.5, 0.9]


def _cfg(**over) -> CnnCfg:
    d = load_cnn().model_dump()
    d.update(seeds=[535], variants=["cnn", "mlp"])
    d["network"] = {"conv_channels": [8, 16], "hidden": [32], "dropout": 0.0}
    d["train"] = {**d["train"], "max_epochs": 60, "patience": 10, "batch_size": 128,
                  "learning_rate": 3e-3, "device": "cpu"}  # fmt: skip
    d.update(over)
    return CnnCfg(**d)


def _data(n=64, d=5, c=3, s=9, seed=0, grid=True):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n, c, s, s)).astype("float32") if grid else None
    return cnn.Data(g, rng.normal(size=(n, d)).astype("float32"), rng.normal(size=n))


# --------------------------------------------------------------------------- config
def test_shipped_config_loads():
    cfg = load_cnn()
    assert cfg.variants == ["cnn", "mlp"]
    assert set(cfg.log1p_channels) <= set(CHANNELS)


def test_unknown_variant_and_duplicates_are_rejected():
    d = load_cnn().model_dump()
    with pytest.raises(ValueError):
        CnnCfg(**{**d, "variants": ["resnet"]})
    with pytest.raises(ValueError):
        CnnCfg(**{**d, "seeds": [1, 1]})


# --------------------------------------------------------------------------- inputs
def test_prep_uses_training_stats_fills_missing_and_flags_it():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [0.0, 0.0, 0.0, 100.0],
                      "c": [5.0, 5.0, 5.0, 5.0]})  # fmt: skip
    prep = cnn.fit_prep(X, None, [], _cfg(log1p_min_skew=1.5))
    assert prep.fill[0] == 2.0  # median of the observed values
    assert prep.log1p.tolist() == [False, True, False]  # b: non-negative and skewed
    T = prep.tab(X)
    assert T.shape == (4, 4)  # three columns + one missing indicator (only a has NaN)
    assert T[:, 3].tolist() == [0, 0, 1, 0]
    assert np.allclose(T[:, 2], 0)  # constant column: no division by zero
    assert np.isfinite(prep.tab(pd.DataFrame({"a": [np.nan], "b": [1e6], "c": [9.0]}))).all()


def test_grid_scaling_is_per_channel_and_log1p_only_where_asked():
    rng = np.random.default_rng(0)
    G = np.stack([rng.gamma(1, 10, (50, 9, 9)), rng.normal(-5, 3, (50, 9, 9))], axis=1)
    cfg = _cfg(log1p_channels=["total_precip_mm"])
    prep = cnn.fit_prep(pd.DataFrame({"a": np.arange(50.0)}), G,
                        ["total_precip_mm", "min_temp_c"], cfg)  # fmt: skip
    assert prep.g_log1p.tolist() == [True, False]
    S = prep.grid(G)
    assert S.dtype == np.float32
    assert np.allclose(S.mean(axis=(0, 2, 3)), 0, atol=1e-5)
    assert np.allclose(S.std(axis=(0, 2, 3)), 1, atol=1e-4)
    with pytest.raises(ValueError, match="NaN"):
        prep.grid(np.where(np.arange(81).reshape(1, 1, 9, 9) == 0, np.nan, G[:1]))


# --------------------------------------------------------------------------- network
@pytest.mark.parametrize("variant", ["cnn", "mlp"])
def test_outputs_never_cross_and_shapes_match(variant):
    net = cnn.make_net(variant, 3, 5, 8, _cfg()).eval()
    d = _data(grid=variant == "cnn")
    torch.manual_seed(0)
    for p in net.parameters():  # extreme weights must still give ordered quantiles
        p.data.normal_(0, 5)
    g = torch.from_numpy(d.g) if d.g is not None else None
    q = net(g, torch.from_numpy(d.t)).detach().numpy()
    assert q.shape == (64, 8)
    assert (np.diff(q, axis=1) >= 0).all()  # equal only where a step underflows


def test_mlp_ignores_the_grid_and_cnn_uses_it():
    cfg = _cfg()
    d = _data()
    t = torch.from_numpy(d.t)
    g1, g2 = torch.from_numpy(d.g), torch.from_numpy(-d.g)
    mlp, net = cnn.make_net("mlp", 3, 5, 3, cfg).eval(), cnn.make_net("cnn", 3, 5, 3, cfg).eval()
    assert torch.equal(mlp(g1, t), mlp(None, t))
    assert not torch.allclose(net(g1, t), net(g2, t))


def test_pinball_loss_matches_the_definition():
    q = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    z = torch.tensor([0.5, 2.5])
    taus = torch.tensor([0.25, 0.75])
    # row 1: 0.25*0.5, 0.25*0.5 (above, below) ; row 2: same pattern
    want = np.mean([0.25 * 0.5, (1 - 0.75) * 0.5, 0.25 * 0.5, (1 - 0.75) * 0.5])
    assert float(cnn.pinball_loss(q, z, taus)) == pytest.approx(want)


# --------------------------------------------------------------------------- training
def test_training_learns_a_patch_signal_and_is_reproducible():
    rng = np.random.default_rng(1)
    n = 600
    g = rng.normal(size=(n, 2, 9, 9)).astype("float32")
    z = 2 * g[:, 0, 3:6, 3:6].mean(axis=(1, 2)) + rng.normal(0, 0.1, n)
    t = rng.normal(size=(n, 3)).astype("float32")
    tr, va = cnn.Data(g[:500], t[:500], z[:500]), cnn.Data(g[500:], t[500:], z[500:])
    cfg = _cfg()
    m1, ep, loss = cnn.fit_net("cnn", tr, va, TAUS, cfg, seed=7)
    m2, ep2, loss2 = cnn.fit_net("cnn", tr, va, TAUS, cfg, seed=7)
    assert (ep, loss) == (ep2, loss2)
    mlp, _, loss_mlp = cnn.fit_net("mlp", tr, va, TAUS, cfg, seed=7)
    assert loss < 0.85 * loss_mlp  # the signal is only in the patch
    assert 1 <= ep <= cfg.train.max_epochs


def test_fixed_epochs_needs_no_validation_and_exactly_one_mode():
    tr = _data(n=40)
    cfg = _cfg()
    m, ep, _ = cnn.fit_net("cnn", tr, None, TAUS, cfg, seed=1, epochs=3)
    assert ep == 3
    with pytest.raises(ValueError):
        cnn.fit_net("cnn", tr, tr, TAUS, cfg, seed=1, epochs=3)
    with pytest.raises(ValueError):
        cnn.fit_net("cnn", tr, None, TAUS, cfg, seed=1)


def test_predict_returns_fractions_in_range_and_sorted():
    cfg = _cfg()
    d = _data(n=50)
    m, _, _ = cnn.fit_net("cnn", d, None, TAUS, cfg, seed=1, epochs=2)
    Q = cnn.predict(m, d, Transform("log", 1e-4), batch=16)
    assert Q.shape == (50, 3)
    assert ((Q >= 0) & (Q <= 1)).all()
    assert (np.diff(Q, axis=1) >= 0).all()


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def synthetic():
    """A panel whose outages depend on gust (tabular) and on a hidden storm-core
    intensity that exists only in the weather patches."""
    from test_lgbm_point import _panel

    p = _panel(storms_per_year=30, counties=10, seed=3)
    rng = np.random.default_rng(3)
    hidden = rng.uniform(0, 1, len(p))
    p["peak_frac"] = np.clip(p["peak_frac"] * np.exp(2.5 * (hidden - 0.5)), 0, 1)
    X = rng.normal(0, 1, (len(p), len(CHANNELS), 9, 9)).astype("float32")
    X[:, 0, 3:6, 3:6] += 3 * hidden[:, None, None].astype("float32")
    X[:, 2:6] = np.abs(X[:, 2:6])  # precipitation-like channels are non-negative
    grids = {"X": X, "coverage": np.ones(len(p)), "channels": np.array(CHANNELS),
             "storm_id": p["storm_id"].to_numpy(), "fips": p["fips"].to_numpy()}  # fmt: skip
    return p, grids


@pytest.fixture(scope="module")
def result(synthetic):
    p, grids = synthetic
    return cnn.run(p, grids, _cfg(seeds=[535, 536]))


def test_run_names_scores_and_calibrated_variants(result):
    names = set(result.summary["model"])
    for v in ("cnn", "mlp"):
        base = f"{v}_full_log"
        assert {base, base + "_qavg", base + "_cp", base + "_qavg_cp"} <= names
    assert result.epochs.shape[0] == 4  # 2 variants x 2 seeds
    assert set(result.losses) == names
    s = result.summary.set_index("model")
    assert (s["crps"] > 0).all()


def test_cnn_beats_mlp_when_the_patch_carries_signal(result):
    s = result.summary.set_index("model")["crps"]
    assert s["cnn_full_log_qavg_cp"] < 0.9 * s["mlp_full_log_qavg_cp"]


def test_predictions_and_oof_line_up(result, synthetic):
    p, _ = synthetic
    pr = result.predictions
    assert pr["storm_id"].str[:4].eq("2023").all()
    Q = pr[[qm.col("cnn_full_log_qavg_cp", t) for t in load_cnn_taus()]].to_numpy()
    assert (np.diff(Q, axis=1) >= -1e-12).all()
    oof = result.oof
    assert oof["fold"].nunique() == 4  # one fold per training year
    assert oof[qm.col("cnn_full_log", 0.5)].notna().all()
    assert set(result.shifts["model"]) == {f"{v}_full_log{s}" for v in ("cnn", "mlp")
                                           for s in ("", "_qavg")}  # fmt: skip


def load_cnn_taus():
    from outage.config import load_lgbm_quantile

    return list(load_lgbm_quantile().quantiles)


def test_incomplete_patches_stop_the_run(synthetic):
    p, grids = synthetic
    bad = {**grids, "coverage": np.where(np.arange(len(p)) == 0, 0.5, 1.0)}
    with pytest.raises(ValueError, match="make era5"):
        cnn.run(p, bad, _cfg())


def test_reference_losses_read_the_lightgbm_files(tmp_path, monkeypatch, result):
    monkeypatch.setattr(paths, "METRICS_DIR", tmp_path)
    taus = load_cnn_taus()
    pr = result.predictions[["storm_id", "fips", "issue_time", "peak_frac"]].copy()
    y = pr["peak_frac"].to_numpy()
    q = pr.copy()
    for t in taus:
        q[qm.col("lgbmq_full_log_qavg_cp", t)] = np.quantile(y, t) + 0 * y
    q.to_parquet(tmp_path / "quantile_ensemble_predictions_val.parquet")
    pr.to_parquet(tmp_path / "quantile_predictions_val.parquet")
    pr.assign(lgbm_full_log=np.median(y)).to_parquet(tmp_path / "predictions_val.parquet")
    losses, rows = cnn.reference_losses(pr, taus, "peak_frac")
    assert set(losses) == {"lgbmq_full_log_qavg_cp", "lgbm_full_log"}
    assert losses["lgbm_full_log"] == pytest.approx(np.abs(np.median(y) - y))
    assert rows[0]["model"] == "lgbmq_full_log_qavg_cp"
    shuffled = q.iloc[::-1].reset_index(drop=True)
    shuffled.to_parquet(tmp_path / "quantile_ensemble_predictions_val.parquet")
    with pytest.raises(RuntimeError, match="line up"):
        cnn.reference_losses(pr, taus, "peak_frac")


def test_cnn_process_loads_neither_lightgbm_nor_sklearn():
    """On macOS, LightGBM's and scikit-learn's OpenMP libraries next to PyTorch's crash the CNN
    run with a segfault, so nothing the CNN imports may pull them in."""
    import subprocess
    import sys

    code = (
        "import sys, outage.models.cnn, outage.evaluation.bootstrap, outage.evaluation.calibration,"
        " outage.features.grids, outage.features.tabular, outage.evaluation.splits;"
        "print(sorted(m for m in ('lightgbm', 'sklearn') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
