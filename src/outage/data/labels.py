"""Phase 1.5 -- outage and restoration labels for every (storm, county).

Labels are computed from the full 15-min grid (not a clipped copy), one county at a time:

  window        [label_start, label_end]  (from storm_windows; label_end may be truncated)
  peak          max customers_out in [label_start, last event end + peak_search_after_hours]
                (outages peak within hours of the storm; searching all 5 days of the window
                picks up unrelated later events); peak_time = first slot reaching it
  peak_frac     peak / fixed county customers
  peak_sustained_1h   highest level held for a full hour in the same window (robust to
                one-slot glitches); peak_spiky if it is < 25% of the peak (flag only)
  cust_hours    sum(customers_out) x 0.25h from label_start to the end of this outage episode:
                the restoration time if there is a restoration label, else the end of the peak
                search window; never past label_end. Missing slots contribute nothing.
  restoration   hours from peak_time to the first slot with customers_out <= 5% of peak,
                searched on the full grid up to `censor_at_hours` (not limited to the window).
                No label if the peak is below `min_peak_frac` of customers or
                `min_peak_customers`. `restoration_censored` if not reached within the horizon
                or before the data ends. `restoration_stale` if, between peak and restoration,
                the value sits unchanged and non-zero for >= `stale_feed_hours` (frozen feed).

Also stored for exclusion rules and features:
  out_at_issue  customers_out at issue_time (known at prediction time)
  out_at_start  customers_out at label_start (residual from an earlier event)
  frac_missing  share of peak-search slots that are blank or feed-down
  all_missing / all_zero   the county reported nothing in the window

Output: data/interim/labels.parquet

Usage:  uv run python -m outage.data.labels
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from outage.config import load_base, load_targets
from outage.paths import COUNTY_REF, GRID_DIR, LABELS, STORM_COUNTIES, STORMS, ensure_dirs

SLOT = pd.Timedelta(minutes=15)
SLOTS_PER_HOUR = 4
SUSTAIN_SLOTS = 4  # peak_sustained_1h: highest level held for a full hour (4 slots)
SPIKY_RATIO = 0.25  # peak_spiky: the 1h-sustained peak is < 25% of the instantaneous peak


@dataclass
class RestorationRule:
    end_frac: float = 0.05
    censor_hours: float = 168
    min_peak_frac: float = 0.01
    min_peak_customers: int = 100
    stale_hours: float = 12


def longest_flat_run(v: np.ndarray) -> int:
    """Length (in slots) of the longest run of identical, non-zero, non-NaN values."""
    v = np.asarray(v, dtype=float)
    pos = v > 0  # NaN -> False
    if not pos.any():
        return 0
    cont = np.r_[False, (v[1:] == v[:-1]) & pos[1:]]  # continues the previous slot's run
    run_id = np.cumsum(pos & ~cont)
    return int(np.bincount(run_id[pos]).max())


def window_labels(
    vals: np.ndarray,
    i0: int,
    i1: int,
    i_peak_end: int,
    issue_idx: int,
    customers: int,
    rule: RestorationRule,
) -> dict:
    """Labels for one county-storm. `vals` is the county's full series (float, NaN = missing).

    i0 / i1      label_start / label_end slots (label window; i1 may be truncated)
    i_peak_end   last slot in which the peak may occur (last event end + peak_search_after_hours)
    issue_idx    slot of issue_time
    """
    n = len(vals)
    i0c = max(i0, 0)
    i1c = min(i1, n - 1)
    ipc = min(i_peak_end, i1c)
    w = vals[i0c : ipc + 1]  # peak search window
    n_slots = len(w)
    n_missing = int(np.isnan(w).sum())
    out = {
        "n_slots": n_slots,
        "frac_missing": n_missing / n_slots if n_slots else 1.0,
        "out_at_issue": vals[issue_idx] if 0 <= issue_idx < n else np.nan,
        "out_at_start": vals[i0c] if n_slots else np.nan,
        "all_missing": n_slots == 0 or n_missing == n_slots,
        "all_zero": False,
        "peak_customers_out": np.nan,
        "peak_time_idx": -1,
        "customer_hours_lost": np.nan,
        "restoration_hours": np.nan,
        "restoration_censored": False,
        "restoration_stale": False,
        "has_restoration_label": False,
    }
    if out["all_missing"]:
        return out

    peak = np.nanmax(w)
    p = i0c + int(np.nanargmax(w))
    out["all_zero"] = bool(peak == 0)
    out["peak_customers_out"] = float(peak)
    out["peak_time_idx"] = p
    ch_end = ipc  # customer-hours run to the end of the outage episode (set below)

    if peak >= max(rule.min_peak_frac * customers, rule.min_peak_customers):
        out["has_restoration_label"] = True
        horizon = int(rule.censor_hours * SLOTS_PER_HOUR)
        tail = vals[p : min(p + horizon, n - 1) + 1]
        hit = np.flatnonzero(tail <= rule.end_frac * peak)  # NaN compares False: never "restored"
        if len(hit):
            j = int(hit[0])
            out["restoration_hours"] = j / SLOTS_PER_HOUR
            seg = tail[: j + 1]
        else:
            j = len(tail) - 1
            out["restoration_censored"] = True
            out["restoration_hours"] = j / SLOTS_PER_HOUR
            seg = tail
        out["restoration_stale"] = longest_flat_run(seg) >= rule.stale_hours * SLOTS_PER_HOUR
        ch_end = max(ipc, min(p + j, i1c))

    out["customer_hours_lost"] = float(np.nansum(vals[i0c : ch_end + 1])) / SLOTS_PER_HOUR
    return out


def load_county_series(con, fips: str, t0: pd.Timestamp) -> np.ndarray:
    """Full 2019-2024 series for one county as float array indexed by slot number from t0."""
    df = con.execute(
        f"SELECT ts, customers_out FROM '{(GRID_DIR / 'grid_*.parquet').as_posix()}' "
        "WHERE fips = ? ORDER BY ts",
        [fips],
    ).df()
    idx = ((df["ts"] - t0) / SLOT).astype(int).to_numpy()
    if not (np.diff(idx) == 1).all() or idx[0] != 0:
        raise ValueError(f"grid for {fips} is not a contiguous 15-min series from {t0}")
    return df["customers_out"].to_numpy(dtype=float)


def main() -> None:
    base, targets = load_base(), load_targets()
    rt = targets.restoration_target
    rule = RestorationRule(
        end_frac=rt.end_threshold_frac_of_peak,
        censor_hours=rt.censor_at_hours,
        min_peak_frac=rt.min_peak_frac,
        min_peak_customers=rt.min_peak_customers,
        stale_hours=rt.stale_feed_hours,
    )
    ensure_dirs()
    t0 = pd.Timestamp(f"{min(base.study.years)}-01-01")
    sc = pd.read_parquet(STORM_COUNTIES)
    sc = sc[~sc["empty_window"]]
    last_event = sc["storm_id"].map(pd.read_parquet(STORMS).set_index("storm_id")["last_event_utc"])
    sc = sc.assign(
        peak_end=last_event + pd.Timedelta(hours=targets.storm_window.peak_search_after_hours)
    )
    customers = pd.read_parquet(COUNTY_REF).set_index("fips")["total_customers"]

    def to_idx(s: pd.Series) -> np.ndarray:
        return ((s - t0) / SLOT).astype(int).to_numpy()

    con = duckdb.connect()
    rows = []
    for fips, grp in sc.groupby("fips"):
        vals = load_county_series(con, fips, t0)
        # level held for a full hour ending at each slot (NaN anywhere in the hour -> NaN)
        held = pd.Series(vals).rolling(SUSTAIN_SLOTS, min_periods=SUSTAIN_SLOTS).min().to_numpy()
        i0s, i1s = to_idx(grp["label_start"]), to_idx(grp["label_end"])
        ips, iss = to_idx(grp["peak_end"]), to_idx(grp["issue_time"])
        for sid, i0, i1, ip, ii in zip(grp["storm_id"], i0s, i1s, ips, iss, strict=True):
            lab = window_labels(vals, i0, i1, ip, ii, int(customers[fips]), rule)
            hi = min(ip, i1, len(vals) - 1)
            h = held[max(i0, 0) + SUSTAIN_SLOTS - 1 : hi + 1]
            lab["peak_sustained_1h"] = float(np.nanmax(h)) if np.isfinite(h).any() else np.nan
            rows.append({"storm_id": sid, "fips": fips, **lab})

    lab = pd.DataFrame(rows)
    lab["peak_time"] = pd.NaT
    ok = lab["peak_time_idx"] >= 0
    lab.loc[ok, "peak_time"] = t0 + lab.loc[ok, "peak_time_idx"] * SLOT
    lab = lab.drop(columns="peak_time_idx")
    lab["total_customers"] = lab["fips"].map(customers)
    lab["peak_frac"] = lab["peak_customers_out"] / lab["total_customers"]
    lab["customer_hours_frac"] = lab["customer_hours_lost"] / lab["total_customers"]
    lab["peak_sustained_1h_frac"] = lab["peak_sustained_1h"] / lab["total_customers"]
    # A peak that does not hold for an hour is a very fast restoration or a feed glitch.
    # Kept (not excluded) but flagged so models can be checked with and without these rows.
    lab["peak_spiky"] = (lab["peak_customers_out"] > 0) & (
        lab["peak_sustained_1h"].fillna(0) < SPIKY_RATIO * lab["peak_customers_out"]
    )
    lab.to_parquet(LABELS, index=False)

    print(f"labels: {len(lab):,} storm-county rows -> {LABELS}")
    pf = lab["peak_frac"]
    print(f"  peak_frac: median {pf.median():.4f}, p90 {pf.quantile(0.9):.4f}, max {pf.max():.3f}")
    r = lab[lab.has_restoration_label]
    print(f"  restoration labels: {len(r):,} ({r.restoration_censored.mean():.1%} censored, "
          f"{r.restoration_stale.mean():.1%} stale-feed)")  # fmt: skip


if __name__ == "__main__":
    main()
