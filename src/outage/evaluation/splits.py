"""Train / validation / test splits. The unit of splitting is the storm, never the row.

Counties hit by the same storm share its weather and the utility's response, so a storm split
across train and test leaks the answer. Every function here returns *positional* row indices into
the panel exactly as it was passed (use ``panel.iloc[idx]``) and guarantees that no ``storm_id``
appears on two sides of a split.

Two schemes (``config/splits.yaml``; ``docs/decisions.md``, 2026-10-26):

* ``time_split`` -- PRIMARY. Each storm belongs to the UTC year of its ``issue_time``. Train
  2019-2022, validate 2023, test 2024. A storm in an earlier block whose label window runs past
  Jan 1 of a later block is purged from the earlier block, so no training label is measured during
  the period being predicted. ``final=True`` merges train + val for the one-time test run.
* ``grouped_cv`` -- SECONDARY. ``GroupKFold`` on ``storm_id`` over the non-test years, pooled.
  Looser than the time split (it trains on the future), so it is a stability check, not the
  headline number.

Run ``python -m outage.evaluation.splits`` for a summary of both on the real panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from outage.config import SplitsCfg, load_splits

REQUIRED_COLUMNS = ("storm_id", "issue_time", "label_end")
_NONE = ""  # block label for storms that are in no block (purged, or a year not configured)


@dataclass(frozen=True)
class TimeSplit:
    train: np.ndarray
    val: np.ndarray  # empty when final=True
    test: np.ndarray
    purged_storms: tuple[str, ...] = ()  # dropped from an earlier block by the boundary purge
    unassigned_storms: tuple[str, ...] = ()  # issue year in no block (e.g. a gap year in config)

    def blocks(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "val": self.val, "test": self.test}


@dataclass(frozen=True)
class Fold:
    k: int
    train: np.ndarray
    test: np.ndarray


# --------------------------------------------------------------------------- helpers
def storm_table(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per storm: its issue_time, the latest label_end over its counties, issue year."""
    missing = [c for c in REQUIRED_COLUMNS if c not in panel.columns]
    if missing:
        raise KeyError(f"panel is missing columns needed for splitting: {missing}")
    g = panel.groupby("storm_id", sort=True)
    if (g["issue_time"].nunique() > 1).any():
        raise ValueError("a storm has more than one issue_time; splits assume one per storm")
    st = g.agg(
        issue_time=("issue_time", "min"),
        label_end=("label_end", "max"),
        n_rows=("issue_time", "size"),
    )
    st["year"] = st["issue_time"].dt.year
    return st


def _year_start(year: int, like: pd.Series) -> pd.Timestamp:
    """Jan 1 00:00 of `year`, in the same timezone (or naive) as the panel's timestamps."""
    return pd.Timestamp(year=year, month=1, day=1, tz=like.dt.tz)


def _rows_in(panel: pd.DataFrame, storm_ids) -> np.ndarray:
    return np.flatnonzero(panel["storm_id"].isin(set(storm_ids)).to_numpy())


def assert_storm_disjoint(panel: pd.DataFrame, *parts: np.ndarray) -> None:
    """Raise if any two index sets share a row or a storm. Call it on every split you build."""
    sid = panel["storm_id"].to_numpy()
    seen_rows: set[int] = set()
    seen_storms: dict[str, int] = {}
    for i, part in enumerate(parts):
        rows = set(np.asarray(part).tolist())
        if rows & seen_rows:
            raise ValueError(f"split part {i} shares rows with an earlier part")
        seen_rows |= rows
        for s in set(sid[np.asarray(part, dtype=int)]):
            if s in seen_storms:
                raise ValueError(
                    f"storm {s!r} appears in split parts {seen_storms[s]} and {i}: "
                    "a storm must never be split (split by storm_id, not by row)"
                )
            seen_storms[s] = i


# --------------------------------------------------------------------------- primary
def time_split(panel: pd.DataFrame, cfg: SplitsCfg | None = None, final: bool = False) -> TimeSplit:
    """Year-blocked split by storm issue year, with a purge at each block boundary.

    final=False: train / val / test as configured (develop and tune here).
    final=True:  train = train + val years, no val, same test (the one-time final run).
    """
    tcfg = (cfg or load_splits()).time_split
    st = storm_table(panel)
    years = {
        "train": tcfg.model_years if final else tcfg.train_years,
        "val": [] if final else tcfg.val_years,
        "test": tcfg.test_years,
    }
    block = pd.Series(_NONE, index=st.index, dtype=object)
    for name, ys in years.items():
        block[st["year"].isin(ys)] = name
    # A storm whose first event is on Jan 1 of the first study year is issued (24h earlier) in the
    # year before it. It is still the oldest data we have, so it belongs to the first block.
    block[st["year"] < min(years["train"])] = "train"

    purged: list[str] = []
    if tcfg.purge_across_boundary:
        order = [b for b in ("train", "val", "test") if years[b]]
        for name, nxt in zip(order, order[1:], strict=False):
            boundary = _year_start(min(years[nxt]), st["label_end"])
            bad = (block == name) & (st["label_end"] > boundary)
            purged += st.index[bad].tolist()
            block[bad] = _NONE

    parts = {name: _rows_in(panel, st.index[block == name]) for name in years}
    unassigned = sorted(set(st.index[block == _NONE]) - set(purged))
    split = TimeSplit(
        **parts, purged_storms=tuple(sorted(purged)), unassigned_storms=tuple(unassigned)
    )
    assert_storm_disjoint(panel, split.train, split.val, split.test)
    return split


# --------------------------------------------------------------------------- secondary
def grouped_cv(panel: pd.DataFrame, cfg: SplitsCfg | None = None) -> list[Fold]:
    """GroupKFold on storm_id. By default only over the non-test years, and storms whose labels
    run into the test year are left out, so the test year stays untouched."""
    from sklearn.model_selection import GroupKFold  # here, not at the top: see models/cnn.py

    c = cfg or load_splits()
    st = storm_table(panel)
    eligible = pd.Series(True, index=st.index)
    if c.grouped_cv.exclude_test_years:
        eligible &= st["year"] < min(c.time_split.test_years)
        boundary = _year_start(min(c.time_split.test_years), st["label_end"])
        if c.time_split.purge_across_boundary:
            eligible &= st["label_end"] <= boundary
    rows = _rows_in(panel, st.index[eligible])
    groups = panel["storm_id"].to_numpy()[rows]

    folds = []
    for k, (tr, te) in enumerate(
        GroupKFold(n_splits=c.grouped_cv.n_splits).split(rows, groups=groups)
    ):
        fold = Fold(k=k, train=rows[tr], test=rows[te])
        assert_storm_disjoint(panel, fold.train, fold.test)
        folds.append(fold)
    return folds


# --------------------------------------------------------------------------- reporting
def describe(panel: pd.DataFrame, parts: dict[str, np.ndarray]) -> pd.DataFrame:
    """Rows, storms and time span per split part -- for the decision log and sanity checks."""
    out = []
    for name, idx in parts.items():
        sub = panel.iloc[idx]
        out.append(
            {
                "part": name,
                "rows": len(sub),
                "storms": sub["storm_id"].nunique(),
                "first_issue": sub["issue_time"].min() if len(sub) else pd.NaT,
                "last_issue": sub["issue_time"].max() if len(sub) else pd.NaT,
                "last_label_end": sub["label_end"].max() if len(sub) else pd.NaT,
            }
        )
    return pd.DataFrame(out).set_index("part")


def main() -> None:
    from outage import paths

    panel = pd.read_parquet(paths.PANEL)
    pd.set_option("display.width", 140)
    for final in (False, True):
        s = time_split(panel, final=final)
        print(f"\n=== time_split(final={final}) ===")
        print(describe(panel, s.blocks()).to_string())
        print(f"purged at block boundaries: {len(s.purged_storms)} storms {list(s.purged_storms)}")
        print(f"in no block: {len(s.unassigned_storms)} storms {list(s.unassigned_storms)}")
        n = sum(len(v) for v in s.blocks().values())
        n += panel["storm_id"].isin(s.purged_storms + s.unassigned_storms).sum()
        print(f"rows accounted for: {n} of {len(panel)}")
    folds = grouped_cv(panel)
    print("\n=== grouped_cv ===")
    print(describe(panel, {f"fold{f.k}_test": f.test for f in folds}).to_string())


if __name__ == "__main__":
    main()
