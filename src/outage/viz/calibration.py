"""Calibration plot (Phase 3 exit item): does a forecast's q-quantile have q of outcomes below it?

Two panels for the same forecasts on the 2023 validation storms:

* left, the reliability diagram: nominal level against the share of storm-counties at or below
  that quantile. A calibrated forecast lies on the diagonal.
* right, the gap (share minus level) in percentage points, with storm-bootstrap 95% intervals.
  The gaps that matter (2-3 pp) are invisible on a 0-1 scale, so this is the panel to read.

Default forecasts: the model carried forward (5-seed average, conformally corrected), the
single uncorrected quantile model, and each county's storm history as a distribution.

Usage:
    python -m outage.viz.calibration
    python -m outage.viz.calibration --models lgbmq_full_log_qavg_cp lgbmq_full_log_qavg

Reads results/metrics/quantile_predictions_val.parquet (+ quantile_ensemble_predictions_val.parquet
when present), writes results/figures/calibration_val.png and the plotted numbers to
results/metrics/calibration_curve_val.parquet.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.viz import style

DEFAULT_MODELS = ["lgbmq_full_log_qavg_cp", "lgbmq_full_log", "climatology_dist"]
LABELS = {
    "lgbmq_full_log_qavg_cp": "Quantile LightGBM, 5 seeds + conformal",
    "lgbmq_full_log_qavg": "Quantile LightGBM, 5 seeds, uncorrected",
    "lgbmq_full_log_cp": "Quantile LightGBM, 1 seed + conformal",
    "lgbmq_full_log": "Quantile LightGBM, uncorrected",
    "climatology_dist": "County storm history",
    "cnn_full_log_qavg_cp": "CNN on weather patches, 5 seeds + conformal",
    "mlp_full_log_qavg_cp": "Same network without patches, 5 seeds + conformal",
}
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode), each with
# its own marker so identity never rests on color alone.
SERIES = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]
SHORT = {
    "lgbmq_full_log_qavg_cp": "5 seeds + conformal",
    "lgbmq_full_log_qavg": "5 seeds, uncorrected",
    "lgbmq_full_log_cp": "1 seed + conformal",
    "lgbmq_full_log": "uncorrected",
    "climatology_dist": "county history",
    "cnn_full_log_qavg_cp": "CNN + conformal",
    "mlp_full_log_qavg_cp": "no-patch network",
}


def load_predictions(split: str = "val") -> pd.DataFrame:
    """Every forecast's quantile columns for one split, single models and ensembles side by side."""
    m = paths.METRICS_DIR
    f = m / f"quantile_predictions_{split}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found; run `python -m outage.models.quantile` first")
    preds = pd.read_parquet(f)
    ens = m / f"quantile_ensemble_predictions_{split}.parquet"
    if ens.exists():
        e = pd.read_parquet(ens)
        if not np.array_equal(e["storm_id"].to_numpy(), preds["storm_id"].to_numpy()):
            raise RuntimeError("single-model and ensemble prediction rows are not aligned")
        preds = pd.concat([preds, e[[c for c in e.columns if "@" in c]].astype(float)], axis=1)
    return preds


def curve(preds: pd.DataFrame, models, taus, target="peak_frac", **boot) -> pd.DataFrame:
    """Long table: model, tau, share_below, lo, hi, gap, calibration_error (mean |gap|)."""
    from outage.evaluation.calibration import level_coverage_bootstrap
    from outage.models.quantile import col

    out = []
    for name in models:
        cols = [col(name, t) for t in taus]
        missing = [c for c in cols if c not in preds.columns]
        if missing:
            raise KeyError(f"no quantile columns for {name!r} (e.g. {missing[0]})")
        t = level_coverage_bootstrap(
            preds["storm_id"], preds[target], preds[cols].to_numpy(), taus, **boot
        )
        out.append(t.assign(model=name, calibration_error=t["gap"].abs().mean()))
    return pd.concat(out, ignore_index=True)


def _spread_labels(y, min_gap):
    """Nudge label positions apart vertically (keeps order), so direct labels never overlap."""
    order = np.argsort(y)
    pos = np.asarray(y, dtype=float).copy()
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        pos[b] = max(pos[b], pos[a] + min_gap)
    return pos


def plot(table: pd.DataFrame, out, title_suffix: str = "2023 validation storms") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply_style()
    models = list(dict.fromkeys(table["model"]))
    if len(models) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} forecasts per plot, got {len(models)}")
    taus = np.sort(table["tau"].unique())
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.45], "wspace": 0.28}
    )

    # left: reliability diagram on the true level scale
    ax1.plot([0, 1], [0, 1], color=style.INK_2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    for name, (c, mk) in zip(models, SERIES, strict=False):
        t = table[table["model"] == name]
        ax1.plot(t["tau"], t["share_below"], color=c, lw=1.6, marker=mk, ms=5.5,
                 mec=style.SURFACE, mew=0.9, zorder=3)  # fmt: skip
    ax1.set(xlim=(0, 1), ylim=(0, 1), xlabel="Forecast quantile level")
    ax1.set_ylabel("Share of outcomes at or below it")
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax1.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax1.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax1.grid(color=style.GRID_LINE, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.plot([0.04, 0.11], [0.93, 0.93], color=style.INK_2, lw=0.8, ls=(0, (4, 3)),
             transform=ax1.transAxes)  # fmt: skip
    ax1.text(0.13, 0.93, "perfect calibration", va="center", fontsize=8, color=style.INK_2,
             transform=ax1.transAxes)  # fmt: skip
    ax1.set_title("Reliability")

    # right: the gap in pp, levels evenly spaced so the tail levels (90, 95, 99%) are readable
    x = np.arange(len(taus))
    dodge = np.linspace(-0.16, 0.16, len(models)) if len(models) > 1 else [0.0]
    ax2.axhline(0, color=style.INK_2, lw=0.8, zorder=1)
    ends = []
    for k, (name, (c, mk)) in enumerate(zip(models, SERIES, strict=False)):
        t = table[table["model"] == name].sort_values("tau")
        g = 100 * t["gap"].to_numpy()
        lo = 100 * (t["lo"] - t["tau"]).to_numpy()
        hi = 100 * (t["hi"] - t["tau"]).to_numpy()
        xs = x + dodge[k]
        ax2.vlines(xs, lo, hi, color=c, lw=1.2, alpha=0.55, zorder=2)
        err = 100 * t["calibration_error"].iloc[0]
        ax2.plot(xs, g, color=c, lw=1.6, marker=mk, ms=5.5, mec=style.SURFACE, mew=0.9,
                 zorder=3, label=f"{LABELS.get(name, name)}  (mean gap {err:.1f} pp)")  # fmt: skip
        ends.append((xs[-1], g[-1], SHORT.get(name, name), c, mk))
    ax2.set_xticks(x, [f"{t:.0%}" for t in taus])
    lim = max(4.0, np.ceil(np.abs(ax2.get_ylim()).max()))
    ax2.set_ylim(-lim, lim)
    # direct labels right of the last level: a colored marker carries identity, text stays ink
    label_y = _spread_labels([e[1] for e in ends], min_gap=0.11 * lim)
    x_lab = len(taus) - 0.5 + 0.18
    for (_, _, text, c, mk), yl in zip(ends, label_y, strict=True):
        ax2.plot([x_lab], [yl], marker=mk, ms=5, color=c, mec=style.SURFACE, mew=0.8,
                 clip_on=False)  # fmt: skip
        ax2.text(x_lab + 0.14, yl, text, va="center", fontsize=8, color=style.INK)
    ax2.set_xlim(-0.5, len(taus) - 0.5)
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    ax2.set(xlabel="Forecast quantile level",
            ylabel="Share below minus level (pp)")  # fmt: skip
    ax2.grid(axis="y", color=style.GRID_LINE, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.text(len(taus) - 0.45, lim * 0.93, "above: quantile too high", ha="right", va="top",
             fontsize=8, color=style.INK_2)  # fmt: skip
    ax2.text(len(taus) - 0.45, -lim * 0.93, "below: quantile too low", ha="right", va="bottom",
             fontsize=8, color=style.INK_2)  # fmt: skip
    ax2.set_title("Gap from perfect, with storm-bootstrap 95% intervals")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False,
               fontsize=8.5, handlelength=2.2)  # fmt: skip

    fig.suptitle(f"Calibration of the outage forecasts, {title_suffix}", x=0.06, ha="left",
                 fontsize=13, fontweight="bold", y=1.0)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> None:
    from outage.config import load_evaluation, load_lgbm_quantile

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="at most 3 forecasts")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args(argv)
    taus = list(load_lgbm_quantile().quantiles)
    b = load_evaluation().bootstrap
    table = curve(load_predictions(a.split), a.models, taus,
                  n_resamples=b.n_resamples, seed=b.seed, level=b.level)  # fmt: skip
    table.to_parquet(paths.METRICS_DIR / f"calibration_curve_{a.split}.parquet", index=False)
    out = paths.FIGURES_DIR / f"calibration_{a.split}.png"
    suffix = "2023 validation storms" if a.split == "val" else "2024 test storms"
    plot(table, out, suffix)
    show = table.assign(**{k: (100 * table[k]).round(1) for k in ("share_below", "lo", "hi")},
                        gap=(100 * table["gap"]).round(1))  # fmt: skip
    print(show.pivot(index="tau", columns="model", values="gap").to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
