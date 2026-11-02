"""Phase 2 -- turn the panel into model inputs.

Which columns are features is decided in ``config/features.yaml``: every column whose name starts
with a feature prefix (county_, hist_, pre_, fc_, cal_), minus an explicit drop list with a reason
for each. Columns are never listed by hand, so a feature added to the panel is picked up
automatically and a renamed one can't silently go missing from one model but not another.

Named feature sets, and every model is run on each:

* ``full``         -- everything, including the perfect-forecast ``fc_*`` weather
* ``full_no_noaa`` -- ablation: ``full`` minus the fc_ columns derived from NOAA reports
* ``pre_storm``    -- only what is known at issue time without a weather forecast (no ``fc_*``)

The gap between full and pre_storm is what a weather forecast is worth to the model.

Usage::

    fs = feature_set(panel.columns, "full")
    X = make_X(panel.iloc[split.train], fs)

Run ``python -m outage.features.tabular`` to print both sets with missing-value rates.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from outage.config import FeaturesCfg, load_features, load_targets

# Keys, metadata and labels of the panel (outage/data/panel.py). None of them carries a feature
# prefix, so prefix selection can't pick them up; this list is a second, explicit guard.
# tests/test_features.py checks it against panel.LABEL_COLS so the two can't drift apart.
KEY_COLS = ("storm_id", "fips", "state_fips")
META_COLS = (
    "issue_time",
    "label_start",
    "label_end",
    "truncated",
    "first_event_utc",
    "last_event_utc",
    "total_customers",
)
LABEL_COLS = (
    "peak_customers_out",
    "peak_frac",
    "peak_time",
    "customer_hours_lost",
    "customer_hours_frac",
    "peak_sustained_1h",
    "peak_sustained_1h_frac",
    "peak_spiky",
    "restoration_hours",
    "restoration_censored",
    "restoration_stale",
    "restoration_usable",
)
NEVER_FEATURES = frozenset(KEY_COLS + META_COLS + LABEL_COLS)


@dataclass(frozen=True)
class FeatureSet:
    name: str
    columns: tuple[str, ...]  # model inputs, in panel order
    categorical: tuple[str, ...]  # subset of columns, encoded with fixed levels by make_X
    dropped: tuple[str, ...]  # had a feature prefix but were removed (drop list or set rule)

    def __len__(self) -> int:
        return len(self.columns)


def feature_set(
    columns: Iterable[str], name: str = "full", cfg: FeaturesCfg | None = None
) -> FeatureSet:
    """Pick the model inputs for feature set `name` from a list of panel columns."""
    cfg = cfg or load_features()
    if name not in cfg.sets:
        raise KeyError(f"unknown feature set {name!r}; configured: {sorted(cfg.sets)}")
    excluded = tuple(cfg.sets[name].exclude_prefixes)
    excluded_cols = set(cfg.sets[name].exclude_columns)
    prefixed = [c for c in columns if c.startswith(tuple(cfg.prefixes))]
    keep = [
        c
        for c in prefixed
        if c not in cfg.drop
        and c not in excluded_cols
        and not (excluded and c.startswith(excluded))
    ]
    leaked = sorted(set(keep) & NEVER_FEATURES)
    if leaked:
        raise ValueError(f"key/meta/label columns selected as features: {leaked}")
    if not keep:
        raise ValueError(f"feature set {name!r} selected no columns")
    return FeatureSet(
        name=name,
        columns=tuple(keep),
        categorical=tuple(c for c in keep if c in cfg.categorical),
        dropped=tuple(c for c in prefixed if c not in keep),
    )


def category_levels(column: str) -> list[str]:
    """The fixed, ordered levels of a categorical feature."""
    if column == "fc_storm_type":
        return sorted(load_targets().storm_window.event_types)
    raise KeyError(f"no fixed category levels defined for {column!r}")


def make_X(panel: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    """The model input matrix: the feature-set columns, numeric or fixed-level categorical."""
    missing = [c for c in fs.columns if c not in panel.columns]
    if missing:
        raise KeyError(f"panel is missing feature columns: {missing}")
    X = panel.loc[:, list(fs.columns)].copy()
    for c in fs.categorical:
        levels = category_levels(c)
        values = X[c].astype("object")
        unknown = sorted(set(values.dropna()) - set(levels))
        if unknown:
            raise ValueError(f"{c} has values outside its fixed levels: {unknown}")
        X[c] = pd.Categorical(values, categories=levels)
    bad = [
        c
        for c in X.columns
        if c not in fs.categorical
        and not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))
    ]
    if bad:
        raise TypeError(f"non-numeric feature columns (mark them categorical or drop): {bad}")
    return X


def summary(panel: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    """Per-feature group, dtype and missing rate -- for eyeballing a feature set."""
    X = make_X(panel, fs)
    return pd.DataFrame(
        {
            "group": [c.split("_", 1)[0] for c in X.columns],
            "dtype": X.dtypes.astype(str).to_numpy(),
            "missing_pct": (100 * X.isna().mean()).round(1).to_numpy(),
        },
        index=X.columns,
    )


def main() -> None:
    from outage import paths
    from outage.evaluation.splits import time_split

    panel = pd.read_parquet(paths.PANEL)
    train = panel.iloc[time_split(panel).train]
    pd.set_option("display.width", 140)
    for name in load_features().sets:
        fs = feature_set(panel.columns, name)
        print(f"\n=== {name}: {len(fs)} features (missing % on the train block) ===")
        print(summary(train, fs).to_string())
        print(f"dropped: {list(fs.dropped)}")


if __name__ == "__main__":
    main()
