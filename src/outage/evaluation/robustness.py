"""Robustness checks: do the Phase 2 conclusions survive other reasonable label choices?

Each variant in ``config/evaluation.yaml`` (``robustness:``) changes the panel or the target, then
reruns, exactly as in the main run: the baselines (on the variant's target), the four tuned
LightGBM models (``models/lgbm_point.py``), and the paired storm bootstrap for every configured
comparison. The main run is repeated alongside, so all columns of the summary are computed the
same way.

The question per comparison is: does the verdict (model better / no clear difference /
reference better) stay the same? Numbers are not comparable ACROSS variants (different targets
and rows), only the verdicts and relative differences are.

Run ``python -m outage.evaluation.robustness`` (about 3x the time of the main model run).
Writes results/metrics/robustness_models_val.parquet and robustness_diffs_val.parquet.
"""

from __future__ import annotations

import pandas as pd

from outage.config import (
    EvaluationCfg,
    LgbmPointCfg,
    RobustnessVariantCfg,
    load_evaluation,
    load_lgbm_point,
)

MAIN = "main"


def variant_panel(panel: pd.DataFrame, v: RobustnessVariantCfg) -> pd.DataFrame:
    p = panel
    if v.drop_rows_where:
        flag = p[v.drop_rows_where]
        if flag.isna().any() or not set(flag.unique()) <= {True, False}:
            raise ValueError(f"{v.drop_rows_where!r} must be a boolean column without NaN")
        p = p[~flag.astype(bool)]
    if v.target:
        if v.target not in p.columns:
            raise KeyError(f"target {v.target!r} is not a panel column")
        if p[v.target].isna().any():
            raise ValueError(f"target {v.target!r} has missing values")
    return p.reset_index(drop=True)


def run_variant(
    panel: pd.DataFrame,
    v: RobustnessVariantCfg | None = None,
    lgbm_cfg: LgbmPointCfg | None = None,
    eval_cfg: EvaluationCfg | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-model metrics with intervals, paired differences) for one variant; v=None = main."""
    from outage.evaluation import bootstrap as bs
    from outage.evaluation.splits import time_split
    from outage.models import lgbm_point as lp

    lcfg = lgbm_cfg or load_lgbm_point()
    p = panel
    if v is not None:
        p = variant_panel(panel, v)
        if v.target:
            lcfg = lcfg.model_copy(update={"target": v.target})
    _, _, models = lp.run(p, lcfg)
    pred = lp.predictions_val(p, models, lcfg)
    models_df, diffs = bs.run(pred, cfg=eval_cfg, target=lcfg.target)
    val = p.iloc[time_split(p).val]
    tag = {
        "variant": MAIN if v is None else v.name,
        "target": lcfg.target,
        "n_val_rows": len(val),
        "n_val_storms": val["storm_id"].nunique(),
        "n_train_rows": len(time_split(p).train),
    }
    return models_df.assign(**tag), diffs.assign(**tag)


def run(
    panel: pd.DataFrame,
    lgbm_cfg: LgbmPointCfg | None = None,
    eval_cfg: EvaluationCfg | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main run plus every configured variant, stacked."""
    ecfg = eval_cfg or load_evaluation()
    variants: list[RobustnessVariantCfg | None] = [None, *ecfg.robustness]
    ms, ds = [], []
    for v in variants:
        if verbose:
            print(f"--- {MAIN if v is None else v.name}", flush=True)
        m, d = run_variant(panel, v, lgbm_cfg, ecfg)
        ms.append(m)
        ds.append(d)
    return pd.concat(ms, ignore_index=True), pd.concat(ds, ignore_index=True)


SYMBOL = {"model better": "better", "reference better": "WORSE", "no clear difference": "~"}


def agreement(verdicts: pd.Series, rel: pd.Series) -> str:
    """yes: same verdict everywhere. borderline: verdicts differ only between a clear result and
    'no clear difference', always in the same direction. NO: the direction flips somewhere."""
    if verdicts.nunique() == 1:
        return "yes"
    clear = set(verdicts) - {"no clear difference"}
    if len(clear) > 1:  # model better somewhere, reference better elsewhere
        return "NO"
    if clear == {"model better"} and (rel > 0).any():  # clear win, but a point estimate says worse
        return "NO"
    if clear == {"reference better"} and (rel < 0).any():
        return "NO"
    return "borderline"


def summary(diffs: pd.DataFrame) -> pd.DataFrame:
    """One row per (comparison, metric), one column per variant: relative difference + verdict,
    plus whether the variants agree (see `agreement`)."""
    d = diffs.assign(
        cell=diffs["rel_pct"].map("{:+.1f}%".format) + " " + diffs["verdict"].map(SYMBOL)
    )
    keys = ["model", "reference", "metric"]
    order = list(dict.fromkeys(d["variant"]))
    wide = d.pivot_table(index=keys, columns="variant", values="cell", aggfunc="first", sort=False)
    verdict = d.pivot_table(
        index=keys, columns="variant", values="verdict", aggfunc="first", sort=False
    )
    rel = d.pivot_table(index=keys, columns="variant", values="rel_pct", sort=False)
    wide = wide[order]
    wide["agree"] = [agreement(verdict.loc[k, order], rel.loc[k, order]) for k in wide.index]
    return wide.reset_index()


def main() -> None:
    from outage import paths
    from outage.config import config_hash, load_features, load_splits

    panel = pd.read_parquet(paths.PANEL)
    ecfg, lcfg = load_evaluation(), load_lgbm_point()
    models, diffs = run(panel, lcfg, ecfg, verbose=True)
    h = config_hash(load_splits(), load_features(), lcfg, ecfg)
    paths.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    models.assign(config_hash=h).to_parquet(
        paths.METRICS_DIR / "robustness_models_val.parquet", index=False
    )
    diffs.assign(config_hash=h).to_parquet(
        paths.METRICS_DIR / "robustness_diffs_val.parquet", index=False
    )

    sizes = diffs.groupby("variant", sort=False)[
        ["target", "n_train_rows", "n_val_rows", "n_val_storms"]
    ].first()
    pd.set_option("display.width", 200)
    print("\nVariants:")
    print(sizes.to_string())
    s = summary(diffs)
    print(
        "\nRelative difference, model vs. reference (negative = model better), "
        "with the 95% storm-bootstrap verdict:"
    )
    print(s.to_string(index=False))
    n = s["agree"].value_counts()
    print(
        f"\n{n.get('yes', 0)} of {len(s)} verdicts are identical in every variant, "
        f"{n.get('borderline', 0)} borderline (a clear result in some variants, 'no clear "
        f"difference' in others, same direction), {n.get('NO', 0)} reversed."
    )


if __name__ == "__main__":
    main()
