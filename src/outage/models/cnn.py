"""CNN over ERA5 weather grids vs. the same network without them (Phase 3, roadmap 3.3).
Settings: ``config/models/cnn.yaml``; inputs: ``panel.parquet`` and ``grids.npz`` (``make grids``).

Both networks predict the 8 quantile levels of the LightGBM models (``lgbm_quantile.yaml``) for
log(peak_frac + eps), with the pinball loss averaged over levels:

* ``cnn_full_log``: the roadmap's architecture. The 9x9 weather patch goes through
  Conv2d(C, 32, 3) -> BN -> ReLU -> Conv2d(32, 64, 3) -> BN -> ReLU -> global average pool, is
  joined with the tabular ``full`` features, then MLP(64 + D -> 128 -> 64) -> 8 outputs.
* ``mlp_full_log``: the same network without the patch, so cnn vs mlp isolates what the grid adds,
  and mlp vs LightGBM compares a neural network with trees on identical inputs.

The 8 outputs are a base value plus softplus increments, so the quantiles cannot cross.

Training mirrors the LightGBM protocol: inputs standardized on the training block (2019-2022;
skewed non-negative inputs through log1p first, missing tabular values filled with the training
median plus a missing-indicator column), early stopping on the 2023 pinball loss, 5 seeds whose
quantiles are averaged (``_qavg``), and the same conformal correction from leave-one-training-
year-out predictions (``_cp``), each fold refitted for the number of epochs its seed's main fit
chose (standardized on the fold's own training rows).

Run ``python -m outage.models.cnn`` (``make cnn``). Writes results/metrics/cnn_val.parquet
(scores), cnn_predictions_val.parquet, cnn_calibration_val.parquet, cnn_coverage_ci_val.parquet,
cnn_bootstrap_val.parquet (comparisons in ``evaluation.yaml: cnn_comparisons``),
cnn_conformal_shifts_val.parquet; weights and out-of-fold quantiles to models/cnn/.
"""

from __future__ import annotations

import copy
import sys
import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from outage import paths
from outage.config import CnnCfg, load_cnn, load_lgbm_quantile
from outage.evaluation import conformal as cp
from outage.evaluation.crps import crps_quantiles
from outage.models import quantile as qm
from outage.models.lgbm_point import Transform

CP = qm.CP_SUFFIX
QAVG = qm.ENSEMBLE_SUFFIX["qavg"]


def model_name(variant: str, cfg: CnnCfg) -> str:
    return f"{variant}_{cfg.feature_set}_log"


# --------------------------------------------------------------------------- inputs
@dataclass
class Prep:
    """Input scaling fitted on training rows only."""

    fill: np.ndarray  # median per tabular column
    log1p: np.ndarray  # bool per tabular column
    mean: np.ndarray
    std: np.ndarray
    miss_cols: np.ndarray  # columns that get a missing-indicator
    g_log1p: np.ndarray | None  # bool per grid channel
    g_mean: np.ndarray | None
    g_std: np.ndarray | None

    def tab(self, X: pd.DataFrame) -> np.ndarray:
        A = X.to_numpy(float).copy()
        miss = np.isnan(A)
        A = np.where(miss, self.fill, A)
        A[:, self.log1p] = np.log1p(np.clip(A[:, self.log1p], 0, None))
        A = (A - self.mean) / self.std
        return np.hstack([A, miss[:, self.miss_cols].astype(float)]).astype("float32")

    def grid(self, G: np.ndarray) -> np.ndarray:
        if np.isnan(G).any():
            raise ValueError("weather patches contain NaN: is the ERA5 download complete?")
        G = G.astype("float64").copy()
        G[:, self.g_log1p] = np.log1p(np.clip(G[:, self.g_log1p], 0, None))
        return ((G - self.g_mean[None, :, None, None]) / self.g_std[None, :, None, None]).astype(
            "float32"
        )


def fit_prep(X: pd.DataFrame, G: np.ndarray | None, channels, cfg: CnnCfg) -> Prep:
    A = X.to_numpy(float)
    fill = np.nanmedian(A, axis=0)
    fill = np.where(np.isnan(fill), 0.0, fill)
    filled = np.where(np.isnan(A), fill, A)
    skew = pd.DataFrame(filled).skew().to_numpy()
    log1p = (np.nanmin(A, axis=0) >= 0) & (np.nan_to_num(skew) > cfg.log1p_min_skew)
    T = filled.copy()
    T[:, log1p] = np.log1p(T[:, log1p])
    std = T.std(axis=0)
    prep = Prep(
        fill=fill, log1p=log1p, mean=T.mean(axis=0), std=np.where(std > 0, std, 1.0),
        miss_cols=np.flatnonzero(np.isnan(A).any(axis=0)), g_log1p=None, g_mean=None, g_std=None,
    )  # fmt: skip
    if G is not None:
        g_log1p = np.array([c in cfg.log1p_channels for c in channels])
        H = G.astype("float64").copy()
        H[:, g_log1p] = np.log1p(np.clip(H[:, g_log1p], 0, None))
        g_std = H.std(axis=(0, 2, 3))
        prep.g_log1p, prep.g_mean = g_log1p, H.mean(axis=(0, 2, 3))
        prep.g_std = np.where(g_std > 0, g_std, 1.0)
    return prep


# --------------------------------------------------------------------------- network
def make_net(variant: str, n_channels: int, n_tab: int, n_out: int, cfg: CnnCfg):
    import torch
    from torch import nn

    net_cfg = cfg.network

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.variant = variant
            width = 0
            if variant == "cnn":
                layers, c_in = [], n_channels
                for c_out in net_cfg.conv_channels:
                    layers += [nn.Conv2d(c_in, c_out, 3), nn.BatchNorm2d(c_out), nn.ReLU()]
                    c_in = c_out
                self.conv = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
                width = c_in
            mlp, w = [], width + n_tab
            for h in net_cfg.hidden:
                mlp += [nn.Linear(w, h), nn.ReLU(), nn.Dropout(net_cfg.dropout)]
                w = h
            self.mlp = nn.Sequential(*mlp)
            self.head = nn.Linear(w, n_out)

        def forward(self, g, t):
            h = torch.cat([self.conv(g), t], dim=1) if self.variant == "cnn" else t
            raw = self.head(self.mlp(h))
            # non-crossing quantiles: the lowest level, then positive steps up
            steps = nn.functional.softplus(raw[:, 1:])
            return torch.cat([raw[:, :1], raw[:, :1] + torch.cumsum(steps, dim=1)], dim=1)

    return Net()


def pinball_loss(q, z, taus):
    """Mean pinball loss over rows and levels. q: (n, k), z: (n,), taus: (k,) tensors."""
    import torch

    d = z[:, None] - q
    return torch.maximum(taus * d, (taus - 1) * d).mean()


class Data(NamedTuple):
    g: np.ndarray | None  # (n, C, S, S) standardized patches, or None for the mlp
    t: np.ndarray  # (n, D) standardized tabular inputs
    z: np.ndarray  # (n,) log-scale target


def _device(cfg: CnnCfg):
    import torch

    want = cfg.train.device
    if want == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(want)


def _tensors(d: Data, device):
    import torch

    g = torch.from_numpy(d.g).to(device) if d.g is not None else None
    return g, torch.from_numpy(d.t).to(device), torch.from_numpy(d.z.astype("float32")).to(device)


def fit_net(variant, tr: Data, va: Data | None, taus, cfg: CnnCfg, seed: int,
            epochs: int | None = None):  # fmt: skip
    """Train one network. With `va`: early stopping on its loss (returns the best epoch's
    weights). With `epochs`: exactly that many epochs, no validation data needed.
    Returns (model, best_epoch, best_val_loss)."""
    import torch

    if (va is None) == (epochs is None):
        raise ValueError("give either validation data or a fixed number of epochs")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _device(cfg)
    n_ch = tr.g.shape[1] if tr.g is not None else 0
    model = make_net(variant, n_ch, tr.t.shape[1], len(taus), cfg).to(dev)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay
    )
    tau = torch.tensor(taus, dtype=torch.float32, device=dev)
    g, t, z = _tensors(tr, dev)
    vg, vt, vz = _tensors(va, dev) if va is not None else (None, None, None)
    gen = torch.Generator().manual_seed(seed)
    n, bs = len(z), cfg.train.batch_size
    best, best_epoch, best_state, waited = np.inf, 0, None, 0
    for epoch in range(1, (epochs or cfg.train.max_epochs) + 1):
        model.train()
        order = torch.randperm(n, generator=gen).to(dev)
        for i in range(0, n, bs):
            idx = order[i : i + bs]
            if len(idx) < 2:  # BatchNorm needs two rows
                continue
            opt.zero_grad()
            loss = pinball_loss(model(g[idx] if g is not None else None, t[idx]), z[idx], tau)
            loss.backward()
            opt.step()
        if va is None:
            continue
        model.eval()
        with torch.no_grad():
            v = float(pinball_loss(model(vg, vt), vz, tau))
        if v < best - 1e-6:
            best, best_epoch, best_state, waited = v, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= cfg.train.patience:
                break
    if va is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    model.eval()
    return model, best_epoch, best


def predict(model, d: Data, tf: Transform, batch: int = 4096) -> np.ndarray:
    """Quantiles on the fraction scale, (n, k), rows non-decreasing."""
    import torch

    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(d.t), batch):
            gb = torch.from_numpy(d.g[i : i + batch]).to(dev) if d.g is not None else None
            tb = torch.from_numpy(d.t[i : i + batch]).to(dev)
            out.append(model(gb, tb).cpu().numpy())
    return np.sort(tf.inverse(np.concatenate(out)), axis=1)


def oof_net(variant, X: pd.DataFrame, G, z, folds, channels, taus, tf: Transform, cfg: CnnCfg,
            seed: int, epochs: int) -> np.ndarray:  # fmt: skip
    """Out-of-fold quantiles (n, k): per fold, a network fitted on the other folds for `epochs`
    epochs (inputs standardized on those rows), predicting the fold's rows."""
    use_grid = variant == "cnn"
    folds = np.asarray(folds)
    out = np.empty((len(z), len(taus)))
    for f in np.unique(folds):
        te = folds == f
        fp = fit_prep(X[~te], G[~te] if use_grid else None, channels, cfg)
        tr_d = Data(fp.grid(G[~te]) if use_grid else None, fp.tab(X[~te]), z[~te])
        fm, _, _ = fit_net(variant, tr_d, None, taus, cfg, seed, epochs=epochs)
        out[te] = predict(fm, Data(fp.grid(G[te]) if use_grid else None, fp.tab(X[te]), z[te]), tf)
    return out


# --------------------------------------------------------------------------- the experiment
class CnnRun(NamedTuple):
    summary: pd.DataFrame
    calibration: pd.DataFrame
    predictions: pd.DataFrame
    losses: dict
    models: dict  # (variant, seed) -> model
    epochs: pd.DataFrame  # chosen epochs per variant / seed
    shifts: pd.DataFrame
    oof: pd.DataFrame


def run(panel: pd.DataFrame, grids: dict, cfg: CnnCfg | None = None, verbose: bool = False):
    from outage.config import load_splits
    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X

    cfg = cfg or load_cnn()
    taus = list(load_lgbm_quantile().quantiles)
    tf = Transform("log", cfg.log_eps)
    split = time_split(panel)
    tr_idx, va_idx = split.train, split.val
    train, val = panel.iloc[tr_idx], panel.iloc[va_idx]
    for name, idx in (("training", tr_idx), ("validation", va_idx)):
        if (grids["coverage"][idx] < 1).any():
            raise ValueError(f"{name} rows without complete ERA5 patches: finish `make era5`")
    folds = cp.year_folds(train["issue_time"], load_splits().time_split.train_years)
    fs = feature_set(panel.columns, cfg.feature_set)
    Xt_tr, Xt_va = make_X(train, fs), make_X(val, fs)
    G_tr, G_va = grids["X"][tr_idx], grids["X"][va_idx]
    channels = list(grids["channels"])
    y_tr, y_va = train[cfg.target].to_numpy(float), val[cfg.target].to_numpy(float)
    z_tr, z_va = tf.forward(y_tr), tf.forward(y_va)

    preds = val[["storm_id", "fips", "issue_time", cfg.target]].reset_index(drop=True)
    oof = train[["storm_id", "fips", "issue_time", cfg.target]].reset_index(drop=True)
    oof["fold"] = folds
    pcols, ocols, rows, calib, losses, models = {}, {}, [], [], {}, {}
    shift_rows, epoch_rows = [], []

    def data(prep, idx_tab, G, z, use_grid):
        return Data(prep.grid(G) if use_grid else None, prep.tab(idx_tab), z)

    for variant in cfg.variants:
        use_grid = variant == "cnn"
        name = model_name(variant, cfg)
        t0 = time.perf_counter()
        prep = fit_prep(Xt_tr, G_tr if use_grid else None, channels, cfg)
        d_tr = data(prep, Xt_tr, G_tr, z_tr, use_grid)
        d_va = data(prep, Xt_va, G_va, z_va, use_grid)
        Qs, Qo_s = [], []
        for seed in cfg.seeds:
            m, ep, vloss = fit_net(variant, d_tr, d_va, taus, cfg, seed)
            models[(variant, seed)] = m
            Qs.append(predict(m, d_va, tf))
            epoch_rows.append({"model": name, "seed": seed, "epochs": ep, "val_loss": vloss})
            Qo_s.append(oof_net(variant, Xt_tr, G_tr, z_tr, folds, channels, taus, tf, cfg,
                                seed, ep))  # fmt: skip
            if verbose:
                print(f"  {name} seed {seed}: {ep} epochs, 2023 loss {vloss:.4f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)  # fmt: skip
        variants = {name: (Qs[0], Qo_s[0]),
                    name + QAVG: (qm.combine_seeds(Qs, taus, "qavg"),
                                  qm.combine_seeds(Qo_s, taus, "qavg"))}  # fmt: skip
        for vname, (Q, Qo) in variants.items():
            out = {vname: Q}
            for j, tau in enumerate(taus):
                ocols[qm.col(vname, tau)] = Qo[:, j]
            if cfg.conformal is not None:
                scale, _ = cp.choose_scale(y_tr, Qo, taus, folds, cfg.conformal.scales, cfg.log_eps)
                c = cp.shifts(y_tr, Qo, taus, scale, cfg.log_eps)
                out[vname + CP] = cp.apply_shifts(Q, c, scale, cfg.log_eps)
                shift_rows += [{"model": vname, "scale": scale, "tau": t, "shift": float(v)}
                               for t, v in zip(taus, c, strict=True)]  # fmt: skip
            for n_, Qn in out.items():
                crps = crps_quantiles(y_va, Qn, taus)
                row, qc = qm.scores(n_, y_va, Qn, taus, crps)
                rows.append(row)
                calib.append(qc)
                losses[n_] = crps
                for j, tau in enumerate(taus):
                    pcols[qm.col(n_, tau)] = Qn[:, j]
        if verbose:
            r = next(x for x in rows if x["model"] == name + QAVG + CP)
            print(f"{name + QAVG + CP}: CRPS {100 * r['crps']:.3f} pp, 80% covers "
                  f"{r['cover_80']:.1%} ({time.perf_counter() - t0:.0f}s)", flush=True)  # fmt: skip

    return CnnRun(
        summary=pd.DataFrame(rows),
        calibration=pd.concat(calib, ignore_index=True),
        predictions=pd.concat([preds, pd.DataFrame(pcols)], axis=1),
        losses=losses,
        models=models,
        epochs=pd.DataFrame(epoch_rows),
        shifts=pd.DataFrame(shift_rows),
        oof=pd.concat([oof, pd.DataFrame(ocols)], axis=1),
    )


def reference_losses(preds: pd.DataFrame, taus, target: str) -> tuple[dict, list[dict]]:
    """CRPS per row of the LightGBM models and point models the CNN is compared with, on the
    same 2023 rows (read from the quantile and point prediction files)."""
    m = paths.METRICS_DIR
    y = preds[target].to_numpy(float)
    losses, rows = {}, []
    for f in ("quantile_ensemble_predictions_val.parquet", "quantile_predictions_val.parquet"):
        p = pd.read_parquet(m / f)
        if not np.array_equal(p["storm_id"].to_numpy(), preds["storm_id"].to_numpy()):
            raise RuntimeError(f"{f} rows do not line up with the CNN's validation rows")
        for name in ("lgbmq_full_log_qavg_cp", "lgbmq_full_log_qavg", "lgbmq_full_log",
                     "climatology_dist"):  # fmt: skip
            cols = [qm.col(name, t) for t in taus]
            if name in losses or not set(cols) <= set(p.columns):
                continue
            Q = p[cols].to_numpy(float)
            losses[name] = crps_quantiles(y, Q, taus)
            rows.append(qm.scores(name, y, Q, taus, losses[name])[0])
    point = pd.read_parquet(m / "predictions_val.parquet")
    losses["lgbm_full_log"] = np.abs(point["lgbm_full_log"].to_numpy(float) - y)
    return losses, rows


def main() -> None:
    import torch

    from outage.config import config_hash, load_evaluation, load_grids
    from outage.evaluation import calibration as cal
    from outage.evaluation.bootstrap import bootstrap_losses
    from outage.features import grids as gr

    clash = [m for m in ("lightgbm", "sklearn") if m in sys.modules]
    if clash:  # their OpenMP libraries next to PyTorch's segfault on macOS
        raise RuntimeError(f"{clash} imported in the CNN process; keep those imports lazy")
    cfg, ecfg = load_cnn(), load_evaluation()
    taus = list(load_lgbm_quantile().quantiles)
    panel = pd.read_parquet(paths.PANEL)
    grids = gr.load(panel=panel)
    n = f"{len(cfg.seeds)} seeds x {len(cfg.variants)} networks"
    print(f"torch {torch.__version__} on {_device(cfg)}; {n}, each refit on 4 year folds")
    res = run(panel, grids, cfg, verbose=True)
    ref, ref_rows = reference_losses(res.predictions, taus, cfg.target)
    losses = {**res.losses, **ref}
    b = ecfg.bootstrap
    comps = [p for p in ecfg.cnn_comparisons if set(p) <= set(losses)]
    _, diffs = bootstrap_losses(
        res.predictions["storm_id"], res.predictions[cfg.target], losses, comps,
        n_resamples=b.n_resamples, seed=b.seed, level=b.level,
    )  # fmt: skip
    ci = pd.concat(
        [cal.coverage_bootstrap(
            res.predictions["storm_id"], res.predictions[cfg.target],
            res.predictions[[qm.col(n, t) for t in taus]].to_numpy(), taus,
            n_resamples=b.n_resamples, seed=b.seed, level=b.level).assign(model=n)
         for n in res.summary["model"] if n.endswith(CP)],
        ignore_index=True,
    )  # fmt: skip
    h = config_hash(cfg, load_grids(), load_lgbm_quantile(), ecfg)
    m = paths.METRICS_DIR
    res.summary.assign(config_hash=h).to_parquet(m / "cnn_val.parquet", index=False)
    res.calibration.assign(config_hash=h).to_parquet(m / "cnn_calibration_val.parquet", index=False)
    pr = res.predictions
    qcols = [c for c in pr.columns if "@" in c]
    pr.astype({c: "float32" for c in qcols}).assign(config_hash=h).to_parquet(
        m / "cnn_predictions_val.parquet", index=False
    )
    diffs.assign(config_hash=h).to_parquet(m / "cnn_bootstrap_val.parquet", index=False)
    ci.assign(config_hash=h).to_parquet(m / "cnn_coverage_ci_val.parquet", index=False)
    res.shifts.assign(config_hash=h).to_parquet(m / "cnn_conformal_shifts_val.parquet", index=False)
    out = paths.MODELS_DIR / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    res.epochs.assign(config_hash=h).to_parquet(out / "epochs.parquet", index=False)
    res.oof.assign(config_hash=h).to_parquet(out / "oof_train.parquet", index=False)
    for (variant, seed), model in res.models.items():
        torch.save(model.state_dict(), out / f"{variant}_s{seed}.pt")

    pd.set_option("display.width", 200)
    show = pd.concat([res.summary, pd.DataFrame(ref_rows)], ignore_index=True)
    for c in ("crps", "crps_top_decile", "mae_median", "width_80"):
        show[c] = (100 * show[c]).round(3)
    for c in ("cover_50", "cover_80", "cover_90", "below_q95", "below_q99"):
        show[c] = (100 * show[c]).round(1)
    show["calibration_error"] = (100 * show["calibration_error"]).round(2)
    cols = ["model", "crps", "crps_top_decile", "mae_median", "calibration_error", "cover_50",
            "cover_80", "cover_90", "below_q95", "below_q99", "width_80"]  # fmt: skip
    print("\n2023 validation. CRPS in percentage points of customers (lgbm_full_log: CRPS = MAE).")
    print(show[cols].to_string(index=False))
    ep = res.epochs.groupby("model")["epochs"].agg(["min", "median", "max"])
    print("\nEpochs chosen by early stopping on 2023:\n" + ep.to_string())
    d = diffs.copy()
    for c in ("diff", "lo", "hi"):
        d[c] = (100 * d[c]).round(3)
    d["rel_pct"] = d["rel_pct"].round(1)
    print("\nCRPS comparisons (storm bootstrap, 95%; negative = model better):")
    print(d[["model", "reference", "metric", "diff", "rel_pct", "lo", "hi", "verdict"]]
          .to_string(index=False))  # fmt: skip


if __name__ == "__main__":
    main()
