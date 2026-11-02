"""SHAP feature importance for the chosen LightGBM point models, on the validation block.

Uses LightGBM's built-in TreeSHAP (``pred_contrib=True``), so no extra dependency. Per model,
one figure:

* left: mean |SHAP| per feature (how much the feature moves predictions, on average);
* right: every validation row as a dot at its SHAP value, colored by the feature's value
  (percentile within that feature, light = low, dark = high), so the direction shows: e.g. high
  ``fc_max_gust`` pushing predictions up.

Units: raw models explain peak_frac, shown in percentage points of county customers; log models
explain log(peak_frac + eps), so their SHAP values are on the log scale.

Usage:
    python -m outage.viz.importance                         # full_raw and full_log
    python -m outage.viz.importance --models full_raw pre_storm_raw

Reads models/lgbm_point/<set>_<transform>.txt (written by ``python -m outage.models.lgbm_point``)
and writes results/figures/importance_<set>_<transform>.png plus
results/metrics/shap_importance_val.parquet.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.viz import style


def shap_values(booster, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """(per-row SHAP values, one column per feature; expected value per row).
    Row sums plus the expected value equal the model's raw (transformed-scale) prediction."""
    if booster.feature_name() != list(X.columns):
        raise ValueError(
            "model features and X columns differ (feature set changed since training?)"
        )
    c = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(c[:, :-1], columns=X.columns, index=X.index), c[:, -1]


def load(model: str, panel: pd.DataFrame):
    """Booster and validation X for a saved model named '<feature set>_<transform>'."""
    import lightgbm as lgb

    from outage.evaluation.splits import time_split
    from outage.features.tabular import feature_set, make_X

    fs_name, kind = model.rsplit("_", 1)
    path = paths.MODELS_DIR / "lgbm_point" / f"{model}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m outage.models.lgbm_point`")
    val = panel.iloc[time_split(panel).val]
    X = make_X(val, feature_set(panel.columns, fs_name))
    return lgb.Booster(model_file=str(path)), X, kind


def plot(X: pd.DataFrame, shap: pd.DataFrame, title: str, unit: str, scale: float, top: int = 15):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    style.apply_style()
    s = shap * scale
    order = s.abs().mean().sort_values(ascending=False).index[:top][::-1]  # largest on top
    y = np.arange(len(order))
    cmap = LinearSegmentedColormap.from_list("blue", [style.BLUE[k] for k in (100, 300, 500, 700)])
    rng = np.random.default_rng(0)

    fig, (ax_b, ax_s) = plt.subplots(
        1, 2, figsize=(12, 0.42 * len(order) + 1.8), sharey=True, gridspec_kw={"wspace": 0.05}
    )
    ax_b.barh(y, s[order].abs().mean().to_numpy(), height=0.6, color=style.BLUE[450])
    ax_b.set_yticks(y, order)
    ax_b.set_xlabel(f"Mean |SHAP| ({unit})")
    ax_b.grid(axis="x", color=style.GRID_LINE, lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.tick_params(axis="y", length=0)

    for i, f in enumerate(order):
        pct = X[f].rank(pct=True).to_numpy()
        missing = np.isnan(pct)
        jitter = rng.uniform(-0.28, 0.28, len(pct))
        ax_s.scatter(s[f][missing], (i + jitter)[missing], s=5, color=style.NO_DATA_HATCH, lw=0)
        sc = ax_s.scatter(
            s[f][~missing], (i + jitter)[~missing], s=5, c=pct[~missing], cmap=cmap, vmin=0,
            vmax=1, lw=0, rasterized=True,
        )  # fmt: skip
    ax_s.axvline(0, color=style.INK_2, lw=0.8)
    ax_s.set_xlabel(f"SHAP value ({unit}); right = pushes the prediction up")
    ax_s.grid(axis="x", color=style.GRID_LINE, lw=0.6)
    ax_s.set_axisbelow(True)
    ax_s.tick_params(axis="y", length=0)
    cb = fig.colorbar(sc, ax=ax_s, fraction=0.03, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value (percentile)", color=style.INK_2)
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.2, right=0.95, top=1 - 0.75 / fig.get_figheight(), bottom=0.12)
    return fig


def main(argv=None) -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="*", default=["full_raw", "full_log"])
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)

    panel = pd.read_parquet(paths.PANEL)
    rows = []
    for m in a.models:
        booster, X, kind = load(m, panel)
        shap, _ = shap_values(booster, X)
        if kind == "raw":
            unit, scale = "pp of customers", 100.0
        else:
            unit, scale = "log scale", 1.0
        fig = plot(X, shap, f"What drives lgbm_{m} (2023 validation, {len(X):,} rows)", unit,
                   scale, a.top)  # fmt: skip
        out = paths.FIGURES_DIR / f"importance_{m}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"-> {out.relative_to(paths.ROOT)}")
        mean_abs = (shap * scale).abs().mean()
        rows += [{"model": f"lgbm_{m}", "feature": f, "mean_abs_shap": v, "unit": unit}
                 for f, v in mean_abs.items()]  # fmt: skip
    table = pd.DataFrame(rows).sort_values(["model", "mean_abs_shap"], ascending=[True, False])
    paths.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.METRICS_DIR / "shap_importance_val.parquet", index=False)
    print("\nTop 8 features by mean |SHAP|:")
    for m, g in table.groupby("model", sort=False):
        print(
            f"  {m}: "
            + ", ".join(f"{r.feature} {r.mean_abs_shap:.3g}" for r in g.head(8).itertuples())
        )


if __name__ == "__main__":
    main()
