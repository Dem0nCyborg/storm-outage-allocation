"""Phase 7 full evaluation: every results table, with confidence intervals over storms.

Nothing is fitted or chosen here (``config/report.yaml``, decisions.md 2026-11-30): the module
re-summarizes the stored Phase 2-6 results files.

* **Levels:** each policy's total regret (% of the oracle's customer-hours) with a 95% storm
  bootstrap interval, for every Phase 6 setting, mode and policy.
* **Gaps:** model vs reference, in percentage points and relative (model / reference - 1),
  with intervals, for the Phase 6 comparisons (plus ``EXTRA_PAIRS``, not declared in Phase 6,
  marked ``declared = False``). The percentage-point intervals must equal Phase 6's stored ones.
* **Families:** the same by storm family (``storm_families``), within each family's storms.
* **Wilcoxon** with ties at ``wilcoxon_tie_tol`` next to the stored p-values.

The bootstrap is Phase 6's: 2,000 resamples, seed 535, storms in sorted order
(:func:`resample_weights` rebuilds the same matrix).

Run ``python -m outage.evaluation.full_eval`` (part of ``make results``). Writes
results/metrics/eval_{levels,gaps,families,wilcoxon}_{val,test}.parquet; the tables of
docs/results.md come from :mod:`outage.evaluation.results_doc`.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from outage import paths
from outage.config import ReportCfg, load_decision, load_evaluation, load_report
from outage.evaluation import regret as rg

BLOCKS = {"val": "2023", "test": "2024"}
EXTRA_PAIRS = [("dist_exact|prepositioned", "point_lgbm|prepositioned")]
TABLES = ("levels", "gaps", "families", "wilcoxon")


# ---------------------------------------------------------------------------- inputs
def read_block(block: str) -> dict[str, pd.DataFrame]:
    """The stored Phase 6 tables of one block (per-storm regret rebuilt); all files must carry
    one config hash, which is returned under ``"hash"``."""
    from outage.evaluation import decision_val as dv

    m = paths.METRICS_DIR
    hashes = {
        k: set(
            pd.read_parquet(m / f"decision_{k}_{block}.parquet", columns=["config_hash"])[
                "config_hash"
            ]
        )
        for k in ("regret", "storms", "summary", "bootstrap")
    }
    allh = set().union(*hashes.values())
    if len(allh) != 1:
        raise RuntimeError(f"decision_*_{block}.parquet carry several config hashes: {hashes}")
    t = dv.read(block)
    t["hash"] = allh.pop()
    return t


def family_of(storm_type: pd.Series, cfg: ReportCfg) -> pd.Series:
    lookup = {t: f for f, types in cfg.storm_families.items() for t in types}
    return storm_type.astype(str).map(lookup).fillna("other")


def resample_weights(storms: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples, n_storms) counts: how often each storm is drawn. Identical to Phase 6's
    ``bootstrap_regret`` (same generator, same call order)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_resamples, len(storms)))
    for i in range(n_resamples):
        W[i] = np.bincount(rng.integers(0, len(storms), len(storms)), minlength=len(storms))
    return W


def _names(x: pd.DataFrame) -> pd.Series:
    return x["policy"].astype(str) + "|" + x["mode"].astype(str)


def gap_pairs() -> list[tuple[str, str, bool]]:
    return [(a, b, True) for a, b in rg.comparison_pairs(load_decision())] + [
        (a, b, False) for a, b in EXTRA_PAIRS
    ]


# ---------------------------------------------------------------------------- bootstrap
def _boot_one(R: np.ndarray, orc: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(full-sample totals (names,), resampled totals (n_resamples, names)) of total regret %;
    a resample with no storm (possible within a family) gives NaN."""
    full = 100 * R.sum(axis=0) / orc.sum()
    den = W @ orc
    with np.errstate(invalid="ignore", divide="ignore"):
        tot = 100 * (W @ R) / den[:, None]
    tot[den <= 0] = np.nan
    return full, tot


def bootstrap_tables(
    reg: pd.DataFrame, cfg: ReportCfg, n_resamples: int, seed: int, level: float
) -> dict[str, pd.DataFrame]:
    """Levels, gaps and family tables for one block (every Phase 6 setting)."""
    storms = np.sort(reg["storm_id"].unique())
    W = resample_weights(storms, n_resamples, seed)
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    fam = (
        reg.groupby("storm_id")["storm_type"].first().pipe(family_of, cfg).reindex(storms)
    ).to_numpy()
    groups = {"all": np.ones(len(storms), bool)} | {
        f: fam == f for f in sorted(set(fam), key=list(cfg.storm_families).index)
    }
    pairs = gap_pairs()
    levels, gaps, fams = [], [], []
    for key, x in reg.groupby(rg.KEYS, observed=True):
        kd = dict(zip(rg.KEYS, key, strict=True))
        x = x.assign(name=_names(x))
        R = x.pivot(index="storm_id", columns="name", values="regret").reindex(storms)
        orc = x.groupby("storm_id")["oracle_damage"].first().reindex(storms).to_numpy()
        cols = list(R.columns)
        col = {c: i for i, c in enumerate(cols)}
        Rv = R.to_numpy()
        for g, mask in groups.items():
            full, tot = _boot_one(Rv[mask], orc[mask], W[:, mask])
            n_storms = int(mask.sum())
            rows = []
            for c in cols:
                i = col[c]
                rows.append(
                    {
                        **kd,
                        "group": g,
                        "n_storms": n_storms,
                        "name": c,
                        "total_regret_pct": full[i],
                        "lo": np.nanquantile(tot[:, i], lo_q),
                        "hi": np.nanquantile(tot[:, i], hi_q),
                    }
                )
            gap_rows = []
            for a, b, declared in pairs:
                if a not in col or b not in col:
                    continue
                ta, tb = tot[:, col[a]], tot[:, col[b]]
                fa, fb = full[col[a]], full[col[b]]
                dd = ta - tb
                with np.errstate(invalid="ignore", divide="ignore"):
                    rr = 100 * (ta / tb - 1)
                gap_rows.append(
                    {
                        **kd,
                        "group": g,
                        "n_storms": n_storms,
                        "model": a,
                        "reference": b,
                        "declared": declared,
                        "model_total_pct": fa,
                        "reference_total_pct": fb,
                        "diff_pp": fa - fb,
                        "diff_lo": np.nanquantile(dd, lo_q),
                        "diff_hi": np.nanquantile(dd, hi_q),
                        "rel_pct": 100 * (fa / fb - 1) if fb > 0 else np.nan,
                        "rel_lo": np.nanquantile(rr, lo_q),
                        "rel_hi": np.nanquantile(rr, hi_q),
                    }
                )
            if g == "all":
                levels += rows
                gaps += gap_rows
            else:
                fams += [{**r, "kind": "level"} for r in rows]
                fams += [{**r, "kind": "gap"} for r in gap_rows]
    gaps_df = pd.DataFrame(gaps).drop(columns="group")
    gaps_df["verdict"] = verdict(gaps_df["diff_lo"], gaps_df["diff_hi"])
    fam_df = pd.DataFrame(fams)
    fam_df["shown"] = fam_df["n_storms"] >= cfg.family_min_storms
    return {
        "levels": pd.DataFrame(levels).drop(columns="group"),
        "gaps": gaps_df,
        "families": fam_df,
    }


def verdict(lo, hi) -> np.ndarray:
    lo, hi = np.asarray(lo), np.asarray(hi)
    return np.select([hi < 0, lo > 0], ["model better", "reference better"], "no clear difference")


# ---------------------------------------------------------------------------- Wilcoxon
def wilcoxon_tol(reg: pd.DataFrame, boot: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Phase 6's Wilcoxon p-values next to the same test with |difference| < tol as ties."""
    from scipy.stats import wilcoxon

    out = []
    pairs = boot.groupby(rg.KEYS, observed=True)
    for key, x in reg.groupby(rg.KEYS, observed=True):
        x = x.assign(name=_names(x))
        P = x.pivot(index="storm_id", columns="name", values="regret_pct")
        for _, row in pairs.get_group(key).iterrows():
            d = (P[row["model"]] - P[row["reference"]]).to_numpy()
            d = np.where(np.abs(d) < tol, 0.0, d)
            n_eff = int((d != 0).sum())
            p = float(wilcoxon(d, zero_method="wilcox").pvalue) if n_eff else 1.0
            out.append(
                {
                    **dict(zip(rg.KEYS, key, strict=True)),
                    "model": row["model"],
                    "reference": row["reference"],
                    "wilcoxon_p_stored": row["wilcoxon_p"],
                    "wilcoxon_p_tol": p,
                    "n_nonzero": n_eff,
                    "verdict": row["verdict"],
                }
            )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- checks
def check_against_phase6(gaps: pd.DataFrame, boot: pd.DataFrame, atol: float = 1e-9) -> int:
    """Recomputed percentage-point intervals vs Phase 6's stored ones; returns the number of
    declared comparisons checked, raises if any differs."""
    k = [*rg.KEYS, "model", "reference"]
    g = gaps[gaps["declared"]].set_index(k)
    b = boot.set_index(k).reindex(g.index)
    if b["lo"].isna().any():
        raise RuntimeError("a declared comparison is missing from the Phase 6 bootstrap file")
    for mine, theirs in (("diff_pp", "diff_pp"), ("diff_lo", "lo"), ("diff_hi", "hi")):
        err = np.abs(g[mine].to_numpy() - b[theirs].to_numpy())
        if np.nanmax(err) > atol:
            raise RuntimeError(f"{mine} differs from Phase 6's {theirs} by {np.nanmax(err):.3g}")
    if (g["verdict"].to_numpy() != b["verdict"].to_numpy()).any():
        raise RuntimeError("a recomputed verdict differs from Phase 6's")
    return len(g)


# ---------------------------------------------------------------------------- run
def run_block(block: str, log=print) -> dict[str, pd.DataFrame]:
    cfg, b = load_report(), load_evaluation().bootstrap
    t = read_block(block)
    reg = t["regret"]
    log(f"{BLOCKS[block]}: {reg['storm_id'].nunique()} storms, {len(reg):,} per-storm rows")
    out = bootstrap_tables(reg, cfg, b.n_resamples, b.seed, b.level)
    n = check_against_phase6(out["gaps"], t["bootstrap"])
    log(f"  {n} declared intervals and verdicts equal Phase 6's stored ones")
    out["wilcoxon"] = wilcoxon_tol(reg, t["bootstrap"], cfg.wilcoxon_tie_tol)
    w = out["wilcoxon"]
    moved = (w["wilcoxon_p_stored"] < 0.05) != (w["wilcoxon_p_tol"] < 0.05)
    log(
        f"  Wilcoxon with ties at {cfg.wilcoxon_tie_tol:g}: {int(moved.sum())} of {len(w)} "
        "p-values cross 0.05"
    )
    out["hash"] = t["hash"]
    return out


def write(out: dict, block: str) -> None:
    for name in TABLES:
        out[name].assign(config_hash=out["hash"]).to_parquet(
            paths.METRICS_DIR / f"eval_{name}_{block}.parquet", index=False, compression="zstd"
        )


def read(block: str) -> dict[str, pd.DataFrame]:
    return {
        k: pd.read_parquet(paths.METRICS_DIR / f"eval_{k}_{block}.parquet").drop(
            columns="config_hash"
        )
        for k in TABLES
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--blocks", nargs="+", default=list(BLOCKS), choices=list(BLOCKS))
    a = ap.parse_args(argv)
    for block in a.blocks:
        out = run_block(block)
        write(out, block)
        print(f"  wrote eval_{{{','.join(TABLES)}}}_{block}.parquet")


if __name__ == "__main__":
    main()
