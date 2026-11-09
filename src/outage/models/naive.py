"""Trivial baselines for the point forecast (Phase 2). LightGBM must beat both, or the features
are broken. Settings: ``config/models/baselines.yaml``.

* ``Climatology`` -- the county's typical storm peak (mean or median) over its TRAINING storms.
  Counties with fewer than ``min_storms`` training storms use their state's value; a state not
  seen in training uses the overall value.
* ``Persistence`` -- the peak of the county's most recent storm whose label window had ENDED
  strictly before this storm's issue time (its outcome was known when the forecast is made).
  Falls back to climatology when the county has no such storm.

Persistence reads labels from a ``history`` table (normally the whole panel), but only rows with
``label_end < issue_time``. That mirrors operations: by the time a 2023 storm is forecast, the
outcome of an earlier 2023 storm is known. It is the same rule the ``hist_storm_peak_*``
features use, so the comparison with LightGBM is fair. ``tests/test_baselines.py`` checks that
changing any label at or after issue time leaves the prediction unchanged.

Run ``python -m outage.models.naive`` to score both on the validation block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage.config import BaselinesCfg, Stat, load_baselines


class Climatology:
    def __init__(self, stat: Stat = "mean", min_storms: int = 5, target: str = "peak_frac"):
        if stat not in ("mean", "median"):
            raise ValueError(f"stat must be 'mean' or 'median', got {stat!r}")
        self.stat, self.min_storms, self.target = stat, min_storms, target

    @property
    def name(self) -> str:
        return f"climatology_{self.stat}"

    def fit(self, train: pd.DataFrame) -> Climatology:
        y = train[self.target]
        by_county = y.groupby(train["fips"])
        self.county_ = by_county.agg(self.stat)
        self.county_n_ = by_county.size()
        self.state_ = y.groupby(train["state_fips"]).agg(self.stat)
        self.overall_ = float(y.agg(self.stat))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        n = df["fips"].map(self.county_n_).fillna(0).to_numpy()
        county = df["fips"].map(self.county_).to_numpy(dtype=float)
        state = df["state_fips"].map(self.state_).fillna(self.overall_).to_numpy(dtype=float)
        return np.where(n >= self.min_storms, county, state)


class Persistence:
    name = "persistence"

    def __init__(self, fallback: Climatology, target: str = "peak_frac"):
        self.fallback, self.target = fallback, target

    def fit(self, train: pd.DataFrame, history: pd.DataFrame) -> Persistence:
        """train: rows the fallback climatology is fit on.
        history: rows whose labels may be looked up -- only those that ended before issue time."""
        self.fallback.fit(train)
        h = history.sort_values(["fips", "label_end", "storm_id"], kind="stable")
        self.history_ = {
            f: (g["label_end"].to_numpy(), g[self.target].to_numpy(dtype=float))
            for f, g in h.groupby("fips", sort=False)
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = self.fallback.predict(df).astype(float)
        used_fallback = np.ones(len(df), dtype=bool)
        issue = df["issue_time"].to_numpy()
        for fips, idx in df.groupby("fips", sort=False).indices.items():
            if fips not in self.history_:
                continue
            ends, vals = self.history_[fips]
            # last history row with label_end STRICTLY before issue_time
            pos = np.searchsorted(ends, issue[idx], side="left") - 1
            ok = pos >= 0
            out[idx[ok]] = vals[pos[ok]]
            used_fallback[idx[ok]] = False
        self.used_fallback_ = used_fallback
        return out


def make_baselines(cfg: BaselinesCfg | None = None) -> list[Climatology | Persistence]:
    c = cfg or load_baselines()
    clim = [Climatology(s, c.climatology.min_storms, c.target) for s in c.climatology.stats]
    fallback = Climatology(c.persistence.fallback_stat, c.climatology.min_storms, c.target)
    return [*clim, Persistence(fallback, c.target)]


def fit_predict(
    panel: pd.DataFrame, final: bool = False, cfg: BaselinesCfg | None = None
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]]:
    """Fit every baseline on the training block and predict the validation block (final=False)
    or the test block (final=True). Returns (evaluation rows, {name: predictions},
    {name: % of rows that used the persistence fallback})."""
    from outage.evaluation.splits import time_split

    split = time_split(panel, final=final)
    train = panel.iloc[split.train]
    ev = panel.iloc[split.test if final else split.val]
    preds, fallback = {}, {}
    for model in make_baselines(cfg):
        if isinstance(model, Persistence):
            model.fit(train, history=panel)
        else:
            model.fit(train)
        preds[model.name] = model.predict(ev)
        if isinstance(model, Persistence):
            fallback[model.name] = round(100 * model.used_fallback_.mean(), 1)
    return ev, preds, fallback


def evaluate(
    panel: pd.DataFrame, final: bool = False, cfg: BaselinesCfg | None = None
) -> pd.DataFrame:
    """Fit on the training block and score on validation (final=False) or test (final=True)."""
    from outage.evaluation.metrics import point_metrics

    ev, preds, fallback = fit_predict(panel, final=final, cfg=cfg)
    target = (cfg or load_baselines()).target
    rows = []
    for name, pred in preds.items():
        row = {"model": name, "eval_block": "test" if final else "val"}
        row |= point_metrics(ev[target], pred)
        if name in fallback:
            row["fallback_pct"] = fallback[name]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    from outage import paths
    from outage.config import config_hash, load_features, load_splits

    panel = pd.read_parquet(paths.PANEL)
    res = evaluate(panel, final=False)
    res["config_hash"] = config_hash(load_splits(), load_features(), load_baselines())
    pd.set_option("display.width", 140)
    show = res.drop(columns="config_hash").copy()
    for c in ("mae", "rmse", "mae_top_decile", "bias"):
        show[c] = (100 * show[c]).round(3)  # percentage points of county customers
    print("Baselines on the validation block (errors in percentage points of customers):")
    print(show.to_string(index=False))
    out = paths.METRICS_DIR / "baselines_val.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    print(f"-> {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
