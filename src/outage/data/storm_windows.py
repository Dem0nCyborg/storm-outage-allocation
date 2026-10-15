"""Phase 1.3b -- group NOAA events into storms and define each storm's window per county.

Clustering (union-find over event-county rows):
  * two rows join if their time intervals are within `cluster_max_gap_hours` of each other AND
    their counties are the same or adjacent;
  * a cluster spanning more than `cluster_max_span_hours` is split at its largest internal
    time gap, recursively. This stops summer thunderstorm reports chaining into week-long
    "storms". A single continuous long event is never split.

Window (per storm):
  issue_time = window_start = first event begin - pad_before_hours
  label_start              = first event begin + label_start_offset_hours
  window_end               = last event end + pad_after_hours

Counties per storm: the footprint (counties with an event) plus `footprint_buffer_rings` rings
of adjacent counties. Back-to-back storms: storms close in time and space are already merged by
the clustering. Otherwise, if the next storm in the same county starts before this window ends,
this county's label window is truncated at the next storm's label_start (`truncated = True`).
Windows are also clipped to the end of the study period.

Outputs: data/interim/storms.parquet, data/interim/storm_counties.parquet

Usage:  uv run python -m outage.data.storm_windows
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from outage.config import load_base, load_targets
from outage.paths import ADJACENCY, NOAA_EVENTS, STORM_COUNTIES, STORMS, ensure_dirs


class _DSU:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def neighbor_sets(adj: pd.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for f, n in zip(adj["fips"], adj["neighbor_fips"], strict=True):
        out.setdefault(f, set()).add(n)
    return out


def cluster_events(ev: pd.DataFrame, nbrs: dict[str, set[str]], max_gap_h: float) -> np.ndarray:
    """Return a cluster label per row of `ev` (sorted by begin_utc)."""
    ev = ev.reset_index(drop=True)
    begin = ev["begin_utc"].to_numpy()
    end = ev["end_utc"].to_numpy()
    fips = ev["fips"].to_numpy()
    gap = np.timedelta64(int(max_gap_h * 3600), "s")
    dsu = _DSU(len(ev))
    # running max of end times lets us stop scanning back once no earlier event can be close
    order = np.argsort(begin, kind="stable")
    assert (order == np.arange(len(ev))).all(), "events must be sorted by begin_utc"
    for i in range(len(ev)):
        j = i - 1
        near_i = nbrs.get(fips[i], set()) | {fips[i]}
        while j >= 0 and begin[i] - begin[j] <= gap + np.timedelta64(7, "D"):
            if begin[i] - end[j] <= gap and fips[j] in near_i:
                dsu.union(i, j)
            j -= 1
    return np.array([dsu.find(i) for i in range(len(ev))])


def split_long_clusters(ev: pd.DataFrame, labels: np.ndarray, max_span_h: float) -> np.ndarray:
    """Split clusters longer than max_span_h at their largest time gap (recursively)."""
    labels = labels.astype(object).copy()
    max_span = pd.Timedelta(hours=max_span_h)
    queue = list(pd.unique(labels))
    counter = 0
    while queue:
        lab = queue.pop()
        idx = np.flatnonzero(labels == lab)
        sub = ev.iloc[idx]
        if sub["end_utc"].max() - sub["begin_utc"].min() <= max_span:
            continue
        # sweep: running max end vs next begin gives the gaps between merged intervals
        o = np.argsort(sub["begin_utc"].to_numpy(), kind="stable")
        b = sub["begin_utc"].to_numpy()[o]
        e = np.maximum.accumulate(sub["end_utc"].to_numpy()[o])
        gaps = b[1:] - e[:-1]
        if len(gaps) == 0 or gaps.max() <= np.timedelta64(0, "s"):
            continue  # one continuous event block: leave it
        k = int(np.argmax(gaps))
        left, right = idx[o[: k + 1]], idx[o[k + 1 :]]
        counter += 1
        labels[left] = f"{lab}a{counter}"
        labels[right] = f"{lab}b{counter}"
        queue += [labels[left[0]], labels[right[0]]]
    return labels


def build_storms(ev: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    ev = ev.assign(cluster=labels)
    g = ev.groupby("cluster")
    storms = pd.DataFrame(
        {
            "first_event_utc": g["begin_utc"].min(),
            "last_event_utc": g["end_utc"].max(),
            "n_events": g["event_id"].nunique(),
            "n_footprint_counties": g["fips"].nunique(),
            "event_types": g["event_type"].agg(lambda s: "|".join(sorted(set(s)))),
            "dominant_type": g["event_type"].agg(lambda s: s.value_counts().index[0]),
            "max_wind_kt": g["magnitude"].max(),
            "damage_property_usd": g["damage_property_usd"].sum(),
        }
    ).reset_index()
    storms = storms.sort_values(["first_event_utc", "cluster"]).reset_index(drop=True)
    day = storms["first_event_utc"].dt.strftime("%Y%m%d")
    storms["storm_id"] = day + "_" + (storms.groupby(day).cumcount() + 1).astype(str).str.zfill(2)
    return storms, ev


def storm_counties(
    storms: pd.DataFrame,
    ev: pd.DataFrame,
    nbrs: dict[str, set[str]],
    rings: int,
    pad_before_h: int,
    pad_after_h: int,
    label_offset_h: int,
    study_end: pd.Timestamp,
) -> pd.DataFrame:
    rows = []
    cl_to_id = dict(zip(storms["cluster"], storms["storm_id"], strict=True))
    fp = ev.groupby("cluster")["fips"].agg(set)
    for cl, foot in fp.items():
        members = set(foot)
        frontier = set(foot)
        for _ in range(rings):
            frontier = set().union(*(nbrs.get(f, set()) for f in frontier)) - members
            members |= frontier
        for f in members:
            rows.append((cl_to_id[cl], f, f in foot))
    sc = pd.DataFrame(rows, columns=["storm_id", "fips", "in_footprint"])
    sc = sc.merge(storms[["storm_id", "first_event_utc", "last_event_utc"]], on="storm_id")
    sc["issue_time"] = sc["first_event_utc"] - pd.Timedelta(hours=pad_before_h)
    sc["label_start"] = sc["first_event_utc"] + pd.Timedelta(hours=label_offset_h)
    sc["window_end"] = sc["last_event_utc"] + pd.Timedelta(hours=pad_after_h)

    # Back-to-back storms in the same county: truncate at the label_start of the next storm that
    # actually has an event in this county (a storm that only reaches it as a buffer county does
    # not cut the window short).
    sc = sc.sort_values(["fips", "label_start", "storm_id"]).reset_index(drop=True)
    foot_start = sc["label_start"].where(sc["in_footprint"])
    nxt = foot_start.groupby(sc["fips"]).transform(
        lambda s: s[::-1].shift(1).cummin()[::-1]
    )  # next footprint start, strictly after
    trunc = nxt.notna() & (nxt < sc["window_end"])
    sc["label_end"] = sc["window_end"].where(~trunc, nxt)
    sc["truncated"] = trunc
    # Clip to the study period
    past = sc["label_end"] > study_end
    sc.loc[past, "label_end"] = study_end
    sc["truncated"] |= past
    # A storm whose next storm starts before it even began (same label_start) gets an empty window
    sc["empty_window"] = sc["label_end"] <= sc["label_start"]
    return sc.drop(columns=["first_event_utc", "last_event_utc"])


def main() -> None:
    base, targets = load_base(), load_targets()
    sw = targets.storm_window
    ensure_dirs()
    ev = pd.read_parquet(NOAA_EVENTS).sort_values(["begin_utc", "event_id"]).reset_index(drop=True)
    nbrs = neighbor_sets(pd.read_parquet(ADJACENCY))

    labels = cluster_events(ev, nbrs, sw.cluster_max_gap_hours)
    n_raw = len(set(labels))
    labels = split_long_clusters(ev, labels, sw.cluster_max_span_hours)
    storms, ev = build_storms(ev, labels)
    study_end = pd.Timestamp(f"{max(base.study.years)}-12-31 23:45:00")
    sc = storm_counties(
        storms,
        ev,
        nbrs,
        sw.footprint_buffer_rings,
        sw.pad_before_hours,
        sw.pad_after_hours,
        sw.label_start_offset_hours,
        study_end,
    )
    storms = storms.drop(columns="cluster")
    storms.to_parquet(STORMS, index=False)
    sc.to_parquet(STORM_COUNTIES, index=False)

    span = (storms["last_event_utc"] - storms["first_event_utc"]).dt.total_seconds() / 3600
    print(f"storms: {n_raw:,} clusters before splitting -> {len(storms):,} storms")
    print(
        f"  span hours: median {span.median():.1f}, p90 {span.quantile(0.9):.1f}, "
        f"max {span.max():.1f}"
    )
    print(f"  footprint counties: median {storms.n_footprint_counties.median():.0f}, "
          f"max {storms.n_footprint_counties.max()}")  # fmt: skip
    print(f"storm-counties: {len(sc):,} rows ({sc.in_footprint.mean():.0%} in footprint), "
          f"{sc.truncated.mean():.1%} truncated, {sc.empty_window.sum()} empty")  # fmt: skip


if __name__ == "__main__":
    main()
