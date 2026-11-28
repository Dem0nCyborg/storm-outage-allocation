"""Storm-level bootstrap for model comparisons. Settings: ``config/evaluation.yaml``.

Rows from one storm are not independent (shared wind field, shared utility response), so the
unit of resampling is the storm: each resample draws storms with replacement and keeps all of
their counties. For every model it reports each metric with a confidence interval, and for every
configured [model, reference] pair the PAIRED difference (model minus reference, computed on the
same resample, so storm-to-storm luck cancels), its interval, and how often the model won.

A difference whose interval excludes 0 is a result; one that straddles 0 is not distinguishable
from noise at this sample size (230 validation storms).

Run ``python -m outage.evaluation.bootstrap`` after ``python -m outage.models.lgbm_point``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage.config import EvaluationCfg, load_evaluation
from outage.evaluation.metrics import point_metrics

METRICS = ("mae", "rmse", "mae_top_decile")


def storm_groups(storm_ids) -> list[np.ndarray]:
    """Row positions of each storm."""
    codes, uniques = pd.factorize(np.asarray(storm_ids))
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uniques)))
    return np.split(order, starts[1:])


def resample(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Row positions of one bootstrap sample: len(groups) storms drawn with replacement."""
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in pick])


def bootstrap(
    storm_ids,
    y,
    preds: dict[str, np.ndarray],
    comparisons: list[tuple[str, str]],
    n_resamples: int = 2000,
    seed: int = 535,
    level: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-model metrics with intervals, paired differences with intervals)."""
    y = np.asarray(y, dtype=float)
    missing = sorted({n for pair in comparisons for n in pair} - set(preds))
    if missing:
        raise KeyError(f"comparison names with no predictions: {missing}")
    p = {k: np.asarray(v, dtype=float) for k, v in preds.items()}
    groups = storm_groups(storm_ids)
    rng = np.random.default_rng(seed)
    draws = {k: {m: np.empty(n_resamples) for m in METRICS} for k in p}
    for b in range(n_resamples):
        idx = resample(groups, rng)
        for k, v in p.items():
            res = point_metrics(y[idx], v[idx])
            for m in METRICS:
                draws[k][m][b] = res[m]

    full = {k: point_metrics(y, v) for k, v in p.items()}
    return _summarize(full, draws, comparisons, METRICS, level)


def _summarize(full: dict, draws: dict, comparisons, metrics, level: float):
    """Per-model estimates with intervals, and paired differences with verdicts."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    models = pd.DataFrame(
        [
            {
                "model": k,
                "metric": m,
                "estimate": full[k][m],
                "lo": np.quantile(draws[k][m], lo_q),
                "hi": np.quantile(draws[k][m], hi_q),
            }
            for k in full
            for m in metrics
        ]
    )
    diffs = []
    for a, ref in comparisons:
        for m in metrics:
            d = draws[a][m] - draws[ref][m]
            diffs.append(
                {
                    "model": a,
                    "reference": ref,
                    "metric": m,
                    "diff": full[a][m] - full[ref][m],
                    "rel_pct": 100 * (full[a][m] - full[ref][m]) / full[ref][m],
                    "lo": np.quantile(d, lo_q),
                    "hi": np.quantile(d, hi_q),
                    "model_better_pct": 100 * (d < 0).mean(),
                }
            )
    out = pd.DataFrame(diffs)
    out["verdict"] = np.select(
        [out["hi"] < 0, out["lo"] > 0], ["model better", "reference better"], "no clear difference"
    )
    return models, out


def bootstrap_losses(
    storm_ids,
    y,
    losses: dict[str, np.ndarray],
    comparisons: list[tuple[str, str]],
    name: str = "crps",
    n_resamples: int = 2000,
    seed: int = 535,
    level: float = 0.95,
    top_quantile: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same paired storm bootstrap for per-row losses (e.g. CRPS; a point forecast's CRPS is
    its absolute error). Metrics: mean loss over all rows (`name`) and over the rows whose TRUE
    value is in the block's top decile (`name`_top_decile), as for the point metrics."""
    y = np.asarray(y, dtype=float)
    missing = sorted({n for pair in comparisons for n in pair} - set(losses))
    if missing:
        raise KeyError(f"comparison names with no losses: {missing}")
    L = {k: np.asarray(v, dtype=float) for k, v in losses.items()}
    metrics = (name, f"{name}_top_decile")

    def stats(idx):
        top = y[idx] >= np.quantile(y[idx], top_quantile)
        return {
            k: {metrics[0]: v[idx].mean(), metrics[1]: v[idx][top].mean()} for k, v in L.items()
        }

    groups = storm_groups(storm_ids)
    rng = np.random.default_rng(seed)
    draws = {k: {m: np.empty(n_resamples) for m in metrics} for k in L}
    for b in range(n_resamples):
        res = stats(resample(groups, rng))
        for k in L:
            for m in metrics:
                draws[k][m][b] = res[k][m]
    return _summarize(stats(np.arange(len(y))), draws, comparisons, metrics, level)


def run(predictions: pd.DataFrame, cfg: EvaluationCfg | None = None, target: str = "peak_frac"):
    cfg = cfg or load_evaluation()
    keys = {"storm_id", "fips", "issue_time", target, "config_hash"}
    preds = {c: predictions[c].to_numpy() for c in predictions.columns if c not in keys}
    b = cfg.bootstrap
    return bootstrap(
        predictions["storm_id"],
        predictions[target],
        preds,
        cfg.comparisons,
        n_resamples=b.n_resamples,
        seed=b.seed,
        level=b.level,
    )


def main() -> None:
    from outage import paths

    pred = pd.read_parquet(paths.METRICS_DIR / "predictions_val.parquet")
    models, diffs = run(pred)
    models.to_parquet(paths.METRICS_DIR / "bootstrap_models_val.parquet", index=False)
    diffs.to_parquet(paths.METRICS_DIR / "bootstrap_diffs_val.parquet", index=False)

    cfg = load_evaluation().bootstrap
    pct = round(100 * cfg.level)
    n_storms = pred["storm_id"].nunique()
    print(
        f"Paired storm bootstrap on 2023 ({n_storms} storms, {cfg.n_resamples} resamples), "
        f"{pct}% intervals, percentage points of customers. Negative = model better.\n"
    )
    show = diffs.copy()
    for c in ("diff", "lo", "hi"):
        show[c] = (100 * show[c]).round(3)
    show["rel_pct"] = show["rel_pct"].round(1)
    show["model_better_pct"] = show["model_better_pct"].round(1)
    pd.set_option("display.width", 170)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
