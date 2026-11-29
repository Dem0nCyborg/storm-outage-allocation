"""Regret of each crew policy against the hindsight-optimal allocation (Phase 6, roadmap 10.5-10.6).

``regret = damage(policy's crews, truth) - damage(oracle's crews, truth)``, never negative (the
policy's crews at work are a feasible choice for the oracle). Reported absolute (customer-hours)
and as % of the oracle's damage.

The experiment matrix (``config/decision.yaml``, fixed before any run; :func:`settings`):

* ``main``   both modes x every elasticity x every budget share x both restoration inputs
* ``lambda`` own-crew capacity x 0.5 and x 2            (e = 0.6, ``cox_ph``, both modes)
* ``truth``  observed restoration hours where known       (decisions as ``main``; truth changes)
* ``fixed``  fixed budgets of 5..80 crews                  (e = 0.6, ``cox_ph``, both modes)
* ``delta``  a reserve crew worth 0.25 / 0.75 of a placed one (e = 0.6, ``cox_ph``, both modes)

Primary metric: **total regret as % of the oracle's total damage** over the block's storms.
Comparisons: paired storm bootstrap (the same resampled storms for every setting and policy) and
paired Wilcoxon signed-rank on per-storm regret %.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from outage.config import PREPOSITIONED_ONLY, RECOURSE_ONLY, DecisionCfg, load_decision
from outage.decision import optimizer as opt
from outage.decision.damage import DamageParams, coefficients, local_crews
from outage.decision.inputs import Storm, hours_at
from outage.decision.oracle import oracle_allocation

MODES = ("prepositioned", "recourse")
KEYS = [
    "run",
    "elasticity",
    "budget_kind",
    "budget",
    "restoration",
    "lambda_mult",
    "delta",
    "truth",
]


@dataclass(frozen=True)
class Setting:
    run: str
    elasticity: float
    budget_kind: str  # "share" (of the storm's need at the forecast median) or "fixed" (crews)
    budget: float
    restoration: str
    lambda_mult: float
    delta: float
    truth: str  # "model" (restoration model at the true peak) or "observed"


def settings(cfg: DecisionCfg | None = None) -> list[Setting]:
    cfg = cfg or load_decision()
    e0, r0, r1, d0 = (
        cfg.elasticity_main,
        cfg.restoration_model,
        cfg.restoration_sensitivity,
        cfg.recourse_value,
    )
    out = [
        Setting("main", e, "share", b, r, 1.0, d0, "model")
        for r in (r0, r1)
        for e in cfg.elasticity_sweep
        for b in cfg.budget_shares
    ]
    out += [
        Setting("lambda", e0, "share", b, r0, m, d0, "model")
        for m in cfg.local_capacity_sensitivity
        for b in cfg.budget_shares
    ]
    out += [
        Setting("truth", e0, "share", b, r0, 1.0, d0, cfg.truth_hours_sensitivity)
        for b in cfg.budget_shares
    ]
    out += [Setting("fixed", e0, "fixed", b, r0, 1.0, d0, "model") for b in cfg.fixed_budgets]
    out += [
        Setting("delta", e0, "share", b, r0, 1.0, d, "model")
        for d in cfg.recourse_value_sensitivity
        for b in cfg.budget_shares
    ]
    return out


def storm_regret(st: Storm, sets: list[Setting], consts: dict, cfg: DecisionCfg) -> list[dict]:
    """Every setting x mode x policy for one storm. Decisions are cached across settings that
    share them (the truth sensitivity reuses the main run's plans)."""
    g = cfg.restoration_peak_grid
    cpc = consts["customers_per_crew"]
    need = float(st.median_peak @ st.customers) / cpc  # crews the storm needs at the median
    truth_out = float(st.true_peak @ st.customers)
    plans: dict = {}
    A_cache: dict = {}
    rows = []
    for s in sets:
        p = DamageParams(s.elasticity, cpc, consts["local_capacity"] * s.lambda_mult)
        L = local_crews(st.customers, p)
        B = s.budget * need if s.budget_kind == "share" else s.budget
        ak = (s.restoration, s.elasticity, s.lambda_mult)
        if ak not in A_cache:
            A_cache[ak] = {
                pol: coefficients(X, st.customers, hours_at(st.curves[s.restoration], X, g), p)
                for pol, X in st.peaks.items()
                if pol in cfg.policies
            }
        A_pol = A_cache[ak]
        h_true = hours_at(st.curves[s.restoration], st.true_peak, g)
        if s.truth == "observed":
            h_true = np.where(np.isnan(st.observed_hours), h_true, st.observed_hours)
        A_true = coefficients(st.true_peak, st.customers, h_true, p)
        x_or = oracle_allocation(A_true, L, B, s.elasticity)
        D_or = float((A_true * (L + x_or) ** -s.elasticity).sum())
        for mode in MODES:
            for pol in cfg.policies:
                if pol in (RECOURSE_ONLY if mode == "prepositioned" else PREPOSITIONED_ONLY):
                    continue
                pk = (ak, B, mode, s.delta if mode == "recourse" else None, pol)
                if pk not in plans:
                    if pol == "wait_and_see":  # a rule, not optimized: everything in reserve
                        plans[pk] = opt.Plan(np.zeros(st.n), B, np.nan)
                    elif mode == "prepositioned":
                        x = opt.allocate(A_pol[pol], L, B, s.elasticity)
                        plans[pk] = opt.Plan(
                            x, 0.0, opt.prepositioned_objective(x, A_pol[pol], L, s.elasticity)
                        )
                    else:
                        plans[pk] = opt.allocate_recourse(A_pol[pol], L, B, s.elasticity, s.delta)
                plan = plans[pk]
                D = opt.realized_damage(plan.x, plan.reserve, A_true, L, s.elasticity, s.delta)
                rows.append(
                    {
                        **asdict(s),
                        "mode": mode,
                        "policy": pol,
                        "storm_id": st.storm_id,
                        "n_counties": st.n,
                        "storm_type": st.storm_type,
                        "total_out": truth_out,
                        "budget_crews": B,
                        "damage": D,
                        "oracle_damage": D_or,
                        "regret": max(D - D_or, 0.0),
                        "regret_raw": D - D_or,
                        "regret_pct": 100 * max(D - D_or, 0.0) / D_or if D_or > 0 else 0.0,
                        "reserve_share": plan.reserve / B if B > 0 else 0.0,
                        "converged": plan.converged,
                    }
                )
    return rows


def _worker(args):
    st, sets, consts, cfg = args
    return storm_regret(st, sets, consts, cfg)


def run_matrix(
    storms: list[Storm],
    consts: dict,
    cfg: DecisionCfg | None = None,
    sets: list[Setting] | None = None,
    processes: int | None = None,
    log=print,
) -> pd.DataFrame:
    """The whole experiment matrix: one row per storm x setting x mode x policy."""
    import multiprocessing as mp
    import os
    import time

    cfg = cfg or load_decision()
    sets = sets or settings(cfg)
    # largest storms first, so the slowest ones don't finish last
    order = sorted(storms, key=lambda s: -s.n)
    jobs = [(st, sets, consts, cfg) for st in order]
    processes = processes or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.perf_counter()
    out = []
    if processes == 1:
        for j in jobs:
            out.extend(_worker(j))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes) as pool:
            for i, rows in enumerate(pool.imap_unordered(_worker, jobs, chunksize=1)):
                out.extend(rows)
                if (i + 1) % 50 == 0:
                    log(f"  {i + 1}/{len(jobs)} storms ({time.perf_counter() - t0:.0f}s)")
    log(
        f"  {len(jobs)} storms, {len(sets)} settings x {len(MODES)} modes x "
        f"{len(cfg.policies)} policies in {time.perf_counter() - t0:.0f}s"
    )
    df = pd.DataFrame(out)
    for c in ("run", "budget_kind", "restoration", "truth", "mode", "policy", "storm_type"):
        df[c] = df[c].astype("category")
    return df.sort_values([*KEYS, "mode", "policy", "storm_id"]).reset_index(drop=True)


# =========================================================================== summaries
def size_group(n_counties, edges) -> np.ndarray:
    edges = list(edges)
    labels = [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:], strict=False)] + [f"{edges[-1]}+"]
    return np.array(labels, dtype=object)[np.clip(np.digitize(n_counties, edges) - 1, 0, None)]


def summary_table(reg: pd.DataFrame, cfg: DecisionCfg | None = None) -> pd.DataFrame:
    """Per setting x mode x policy: total regret % (primary), storm-average and median regret %,
    the same total by storm-size group and on the top decile of storms by customers out, and the
    average share of crews held in reserve."""
    cfg = cfg or load_decision()
    d = reg.copy()
    d["size_group"] = size_group(d["n_counties"], cfg.size_groups)
    top = d.groupby("storm_id")["total_out"].first()
    top_ids = set(top[top >= top.quantile(0.9)].index)
    d["top_decile"] = d["storm_id"].isin(top_ids)
    k = [*KEYS, "mode", "policy"]

    def agg(x: pd.DataFrame) -> dict:
        r = {
            "n_storms": len(x),
            "total_regret_pct": 100 * x["regret"].sum() / x["oracle_damage"].sum(),
            "mean_regret_pct": x["regret_pct"].mean(),
            "median_regret_pct": x["regret_pct"].median(),
            "regret_custh": x["regret"].sum(),
            "oracle_custh": x["oracle_damage"].sum(),
            "reserve_share": x["reserve_share"].mean(),
            "not_converged": int((~x["converged"].astype(bool)).sum()),
        }
        for gname, gx in x.groupby("size_group"):
            r[f"total_regret_pct_{gname}"] = 100 * gx["regret"].sum() / gx["oracle_damage"].sum()
        t = x[x["top_decile"]]
        r["total_regret_pct_top_decile"] = 100 * t["regret"].sum() / t["oracle_damage"].sum()
        return r

    rows = [{**dict(zip(k, key, strict=True)), **agg(x)} for key, x in d.groupby(k, observed=True)]
    return pd.DataFrame(rows)


def comparison_pairs(cfg: DecisionCfg | None = None) -> list[tuple[str, str]]:
    """(model, reference) as 'policy|mode': the declared pairs within each mode, and each policy
    with vs without recourse."""
    cfg = cfg or load_decision()

    def exists(pol, mode):
        return pol not in (RECOURSE_ONLY if mode == "prepositioned" else PREPOSITIONED_ONLY)

    out = [
        (f"{a}|{m}", f"{b}|{m}")
        for m in MODES
        for a, b in cfg.comparisons
        if exists(a, m) and exists(b, m)
    ]
    out += [
        (f"{p}|recourse", f"{p}|prepositioned")
        for p in cfg.policies
        if exists(p, "recourse") and exists(p, "prepositioned")
    ]
    return out


def bootstrap_regret(
    reg: pd.DataFrame, cfg: DecisionCfg | None = None, n_resamples=2000, seed=535, level=0.95
) -> pd.DataFrame:
    """Paired storm bootstrap of total regret % for every comparison and setting; the SAME
    resampled storms for all of them. Also the Wilcoxon signed-rank p-value on per-storm regret %
    differences and the share of storms where the model did better."""
    from scipy.stats import wilcoxon

    cfg = cfg or load_decision()
    pairs = comparison_pairs(cfg)
    storms = np.sort(reg["storm_id"].unique())
    rng = np.random.default_rng(seed)
    W = np.zeros((n_resamples, len(storms)))
    for i in range(n_resamples):
        W[i] = np.bincount(rng.integers(0, len(storms), len(storms)), minlength=len(storms))
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    out = []
    for key, x in reg.groupby(KEYS, observed=True):
        x = x.assign(name=x["policy"].astype(str) + "|" + x["mode"].astype(str))
        R = x.pivot(index="storm_id", columns="name", values="regret").reindex(storms)
        P = x.pivot(index="storm_id", columns="name", values="regret_pct").reindex(storms)
        orc = x.groupby("storm_id")["oracle_damage"].first().reindex(storms).to_numpy()
        tot = 100 * (W @ R.to_numpy()) / (W @ orc)[:, None]  # (n_resamples, names)
        full = 100 * R.sum().to_numpy() / orc.sum()
        col = {c: i for i, c in enumerate(R.columns)}
        for a, b in pairs:
            if a not in col or b not in col:
                continue
            dd = tot[:, col[a]] - tot[:, col[b]]
            diff = full[col[a]] - full[col[b]]
            pd_ = (P[a] - P[b]).to_numpy()
            if np.allclose(pd_, 0):
                pval = 1.0
            else:
                pval = float(wilcoxon(pd_, zero_method="wilcox").pvalue)
            out.append(
                {
                    **dict(zip(KEYS, key, strict=True)),
                    "model": a,
                    "reference": b,
                    "model_total_pct": full[col[a]],
                    "reference_total_pct": full[col[b]],
                    "diff_pp": diff,
                    "rel_pct": 100 * diff / full[col[b]] if full[col[b]] > 0 else np.nan,
                    "lo": np.quantile(dd, lo_q),
                    "hi": np.quantile(dd, hi_q),
                    "model_better_resamples_pct": 100 * (dd < 0).mean(),
                    "model_better_storms_pct": 100 * (pd_ < -1e-9).mean(),
                    "reference_better_storms_pct": 100 * (pd_ > 1e-9).mean(),
                    "wilcoxon_p": pval,
                }
            )
    b = pd.DataFrame(out)
    b["verdict"] = np.select(
        [b["hi"] < 0, b["lo"] > 0], ["model better", "reference better"], "no clear difference"
    )
    return b


def robustness(boot: pd.DataFrame) -> pd.DataFrame:
    """Per comparison over the main run: in how many of its settings (elasticity x budget share x
    restoration input) each verdict came out. 'robust' = the same clear verdict in all."""
    m = boot[boot["run"] == "main"]
    rows = []
    for (a, b), x in m.groupby(["model", "reference"], sort=False):
        v = x["verdict"].value_counts()
        n = len(x)
        rows.append(
            {
                "model": a,
                "reference": b,
                "settings": n,
                "model_better": int(v.get("model better", 0)),
                "no_clear_difference": int(v.get("no clear difference", 0)),
                "reference_better": int(v.get("reference better", 0)),
                "rel_pct_min": x["rel_pct"].min(),
                "rel_pct_max": x["rel_pct"].max(),
                "robust": (v.get("model better", 0) == n) or (v.get("reference better", 0) == n),
            }
        )
    return pd.DataFrame(rows)
