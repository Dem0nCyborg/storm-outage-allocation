"""Phase 5 -- score the restoration candidates on 2023 and choose one.

Input: ``results/metrics/restoration_predictions_val.parquet``, written by
``python -m outage.models.restoration``.

Metrics, all on the predicted MEDIAN unless named otherwise:

* ``mae``                 hours, uncensored 2023 labels (the choice metric; censored labels have
  no known duration)
* ``mae_top_peak``        the same over labels whose peak is in the top 10% of the block (the
  outages crews care about)
* ``mae_cust``            customer-weighted MAE (weights = peak customers out): errors on big
  outages count for more customers
* ``mae_size_<lo>_<hi>``  MAE within each outage-size bin (``size_bins``)
* ``mae_no_spiky``        without peaks that do not hold for an hour (fast recoveries or glitches)
* ``c_index``             Harrell's concordance, censored labels included (lifelines)
* ``mean_bias_pct``       bias of the predicted MEAN in total customer-hours, sum(peak x mean) vs
  sum(peak x actual) over uncensored labels: what Phase 6's damage function adds up

Comparisons: paired storm bootstrap (``config/evaluation.yaml`` settings) on mae, mae_top_peak and
mae_cust, of every candidate against every simpler one. **Tie rule:** the simplest candidate
that no more complex one beats clearly on ``mae`` is chosen. Then reported for the chosen model:
the ablation without post-storm weather, and its MAE with the Phase 3 forecast median in place
of the true peak (what Phase 6 sees).

Run ``python -m outage.evaluation.restoration_val``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage import paths
from outage.config import RestorationModelCfg, load_evaluation, load_restoration
from outage.evaluation.bootstrap import _summarize, resample, storm_groups
from outage.models import restoration as R

SCORES_VAL = "restoration_scores_val.parquet"
BOOTSTRAP_VAL = "restoration_bootstrap_val.parquet"
CHOICE_VAL = "restoration_choice_val.parquet"
BOOT_METRICS = ("mae", "mae_top_peak", "mae_cust")
TOP_PEAK_QUANTILE = 0.9


def model_keys(pred: pd.DataFrame) -> list[str]:
    return [c[: -len("__median")] for c in pred.columns if c.endswith("__median")]


def check_hash(df: pd.DataFrame, name: str) -> None:
    got, now = set(df["config_hash"]), R.input_hash()
    if got != {now}:
        raise ValueError(f"{name} was made under config {got}, now {now}: rerun make restoration")


def score_table(pred: pd.DataFrame, cfg: RestorationModelCfg | None = None) -> pd.DataFrame:
    """One row per model (and per `__fcpeak` variant): every metric above."""
    from lifelines.utils import concordance_index

    cfg = cfg or load_restoration()
    obs = pred.loc[pred["E"]]
    T, w = obs["T"].to_numpy(), obs["peak_customers_out"].to_numpy(dtype=float)
    top = obs["peak_frac"].to_numpy() >= np.quantile(pred["peak_frac"], TOP_PEAK_QUANTILE)
    b = R.size_bin(obs["peak_frac"], cfg.size_bins)
    spiky = obs["peak_spiky"].to_numpy(dtype=bool)
    rows = []
    variants = [(k, f"{k}__median") for k in model_keys(pred)]
    variants += [(c, c) for c in pred.columns if c.endswith("__fcpeak")]
    for key, col in variants:
        med = obs[col].to_numpy()
        err = np.abs(med - T)
        row = {
            "model": key,
            "n": len(obs),
            "n_censored": int((~pred["E"]).sum()),
            "mae": err.mean(),
            "mae_top_peak": err[top].mean(),
            "mae_cust": (w * err).sum() / w.sum(),
            "mae_no_spiky": err[~spiky].mean(),
            "bias_median": (med - T).mean(),
            "c_index": concordance_index(pred["T"], pred[col], pred["E"]),
        }
        for k in range(len(cfg.size_bins) - 1):
            lo, hi = cfg.size_bins[k], cfg.size_bins[k + 1]
            row[f"mae_size_{lo:g}_{hi:g}"] = err[b == k].mean() if (b == k).any() else np.nan
        mean_col = col.replace("__median", "__mean")
        if mean_col in obs and mean_col != col:
            row["mean_bias_pct"] = 100 * ((w * obs[mean_col]).sum() / (w * T).sum() - 1)
            row["mean_pred_mean"] = obs[mean_col].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mae(pred: pd.DataFrame, keys, comparisons, n_resamples, seed, level):
    """Paired storm bootstrap of BOOT_METRICS (uncensored labels; the top-peak set is fixed on
    the whole block so every resample uses the same threshold)."""
    obs = pred.loc[pred["E"]].reset_index(drop=True)
    T = obs["T"].to_numpy()
    w = obs["peak_customers_out"].to_numpy(dtype=float)
    top = obs["peak_frac"].to_numpy() >= np.quantile(pred["peak_frac"], TOP_PEAK_QUANTILE)
    err = {k: np.abs(obs[f"{k}__median"].to_numpy() - T) for k in keys}

    def stats(idx):
        t = top[idx]
        return {
            k: {
                "mae": e[idx].mean(),
                "mae_top_peak": e[idx][t].mean() if t.any() else np.nan,
                "mae_cust": (w[idx] * e[idx]).sum() / w[idx].sum(),
            }
            for k, e in err.items()
        }

    groups = storm_groups(obs["storm_id"])
    rng = np.random.default_rng(seed)
    draws = {k: {m: np.empty(n_resamples) for m in BOOT_METRICS} for k in keys}
    for i in range(n_resamples):
        res = stats(resample(groups, rng))
        for k in keys:
            for m in BOOT_METRICS:
                draws[k][m][i] = res[k][m]
    return _summarize(stats(np.arange(len(obs))), draws, comparisons, BOOT_METRICS, level)


def choose(diffs: pd.DataFrame, order: list[str], metric: str = "mae") -> tuple[str, pd.DataFrame]:
    """Tie rule: the simplest candidate that no more complex one beats clearly on `metric`."""
    d = diffs.loc[diffs["metric"] == metric]
    rows, chosen = [], None
    for i, m in enumerate(order):
        beaten_by = [
            a
            for a in order[i + 1 :]
            if (d.loc[(d["model"] == a) & (d["reference"] == m), "verdict"] == "model better").any()
        ]
        rows.append({"model": m, "rank": i, "clearly_beaten_by": ", ".join(beaten_by)})
        if chosen is None and not beaten_by:
            chosen = m
    table = pd.DataFrame(rows)
    table["chosen"] = table["model"] == chosen
    return chosen, table


def all_pairs(order: list[str]) -> list[tuple[str, str]]:
    """(more complex, simpler) for every pair of candidates."""
    return [(a, b) for j, a in enumerate(order) for b in order[:j]]


def main() -> None:
    cfg, ecfg = load_restoration(), load_evaluation()
    m = paths.METRICS_DIR
    pred = pd.read_parquet(m / R.PREDICTIONS_VAL)
    check_hash(pred, R.PREDICTIONS_VAL)
    h = R.input_hash()
    pd.set_option("display.width", 200)

    scores = score_table(pred, cfg)
    order = list(cfg.models)
    b = ecfg.bootstrap
    keys = model_keys(pred)
    pairs = all_pairs(order) + [(k, f"{k}__no_post") for k in order if f"{k}__no_post" in keys]
    models_ci, diffs = bootstrap_mae(pred, keys, pairs, b.n_resamples, b.seed, b.level)
    chosen, choice = choose(diffs, order)

    scores.assign(config_hash=h).to_parquet(m / SCORES_VAL, index=False)
    out = pd.concat([models_ci.assign(kind="model"), diffs.assign(kind="diff")], ignore_index=True)
    out.assign(config_hash=h).to_parquet(m / BOOTSTRAP_VAL, index=False)
    choice.assign(config_hash=h).to_parquet(m / CHOICE_VAL, index=False)

    show = ["model", "mae", "mae_top_peak", "mae_cust", "mae_no_spiky", "c_index", "mean_bias_pct"]
    print(f"2023: {int(pred['E'].sum())} uncensored labels, {int((~pred['E']).sum())} censored, "
          f"{pred['storm_id'].nunique()} storms")  # fmt: skip
    print(scores[show].round(3).to_string(index=False))
    sizes = [c for c in scores.columns if c.startswith("mae_size_")]
    print("\nMAE by outage size (peak fraction):")
    print(scores[["model", *sizes]].round(2).to_string(index=False))
    d = diffs.loc[diffs["metric"] == "mae"]
    print("\nPaired storm bootstrap, MAE (model minus reference, hours):")
    print(d[["model", "reference", "diff", "rel_pct", "lo", "hi", "verdict"]].round(3)
          .to_string(index=False))  # fmt: skip
    print(f"\nTie rule -> chosen: {chosen}")
    print(choice.to_string(index=False))


if __name__ == "__main__":
    main()
