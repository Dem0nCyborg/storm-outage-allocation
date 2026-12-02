"""Live-demo data (Phase 9, roadmap 13.2): everything the demo app shows, precomputed.

The app (``app/``, a static web page) never fits, samples or optimizes anything. It reads the
JSON files this module writes to ``app/public/data/``:

* ``manifest.json``   what was exported, from which commit and configs, and the checks run
* ``geo/states.json``  US states (GeoJSON, lon/lat); NJ, NY and PA marked as modelled
* ``geo/counties.json`` the 150 study counties with names and customer counts
* ``results.json``     Phase 7 headline levels and money-chart gaps (copied, for the story page)
* ``storms.json``      one row per storm (2023 and 2024, 2+ counties): dates, states, type,
  size, the storm-total forecast range and every plan's headline regret
* ``storms/<id>.json`` per storm: the county forecasts (Phase 3 quantiles, LightGBM point),
  the actual outage every 15 minutes, the storm-total range from the copula scenarios, and
  every plan at every budget share: crews placed, crews held back, crews at work once the
  reserve is sent, modelled restoration hours and customer-hours per county

Plans are recomputed with the Phase 6 code and inputs (``decision.inputs.load_block``, so the
models must be on this machine) at the headline elasticity and restoration model, and every
plan's regret is checked against ``results/metrics/decision_regret_{val,test}.parquet``; the
export stops on any mismatch. Nothing is fitted or chosen here.

Customer-hours are the Phase 6 damage model, not observations: county c loses
``O_c x hours_c`` with ``O_c`` its actual peak customers out and ``hours_c`` the modelled
restoration time given the crews at work. The app plays them back as ``O_c`` customers out
from the county's observed peak time for ``hours_c`` hours (labelled "modelled"); the sum over
counties is the Phase 6 damage exactly (checked here).

Run ``python -m outage.demo.export`` (``make demo-data``).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from outage import paths
from outage.config import config_hash, load_decision, load_demo, load_report

OUT_DIR = paths.ROOT / "app" / "public" / "data"
BLOCK_YEAR = {"val": 2023, "test": 2024}
ORACLE = "oracle"
STATE_ABBR = {"34": "NJ", "36": "NY", "42": "PA"}
# fmt: off
STATE_NAMES = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas", "06": "California",
    "08": "Colorado", "09": "Connecticut", "10": "Delaware", "11": "District of Columbia",
    "12": "Florida", "13": "Georgia", "15": "Hawaii", "16": "Idaho", "17": "Illinois",
    "18": "Indiana", "19": "Iowa", "20": "Kansas", "21": "Kentucky", "22": "Louisiana",
    "23": "Maine", "24": "Maryland", "25": "Massachusetts", "26": "Michigan", "27": "Minnesota",
    "28": "Mississippi", "29": "Missouri", "30": "Montana", "31": "Nebraska", "32": "Nevada",
    "33": "New Hampshire", "34": "New Jersey", "35": "New Mexico", "36": "New York",
    "37": "North Carolina", "38": "North Dakota", "39": "Ohio", "40": "Oklahoma", "41": "Oregon",
    "42": "Pennsylvania", "44": "Rhode Island", "45": "South Carolina", "46": "South Dakota",
    "47": "Tennessee", "48": "Texas", "49": "Utah", "50": "Vermont", "51": "Virginia",
    "53": "Washington", "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming",
}
# fmt: on


# ---------------------------------------------------------------------------------- encoding


def encode_series(frac: np.ndarray, scale: int) -> list[int]:
    """Share of customers out -> integer units of 1/scale; missing (NaN) -> -1 (never 0)."""
    f = np.asarray(frac, float)
    out = np.where(np.isnan(f), -1, np.rint(np.clip(f, 0.0, 1.0) * scale))
    return out.astype(int).tolist()


def slot_at(times: pd.DatetimeIndex, ts) -> int | None:
    """Index of the 15-minute slot at time ``ts`` (Phase 1's peak time), None when the series
    does not cover it."""
    if ts is None or pd.isna(ts):
        return None
    k = times.get_indexer([pd.Timestamp(ts)])[0]
    return None if k < 0 else int(k)


def _r(x, nd: int):
    """Round a float or array for JSON; NaN/inf -> None."""
    if isinstance(x, np.ndarray) or isinstance(x, list | tuple):
        return [_r(v, nd) for v in np.asarray(x, float).tolist()]
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _dump(obj, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    path.write_text(s)
    return len(s)


# ---------------------------------------------------------------------------------- plans


def plan_detail(x, reserve: float, A_true, L, h_true, true_peak, customers, p, delta: float):
    """What a plan does when the truth happens: the reserve is sent where it helps most once the
    true peaks are known (Phase 6's ``realized_damage``). Returns crews at work per county (in
    crew units, a held-back crew counting ``delta``), reserve crews sent per county, modelled
    restoration hours and customer-hours per county."""
    from outage.decision import optimizer as opt
    from outage.decision.damage import customers_out, hours_with_crews

    x = np.asarray(x, float)
    u, _ = opt.dispatch(
        np.asarray(L) + x, np.asarray(A_true, float)[None], reserve, p.elasticity, delta
    )
    u = u[0]
    sent = (u - np.asarray(L) - x) / delta if reserve > 0 else np.zeros_like(x)
    hours = hours_with_crews(h_true, true_peak, customers, u, p)
    ch = customers_out(true_peak, customers) * hours
    return u, sent, hours, ch


def storm_plans(st, consts: dict, plan_keys: list[str], shares: list[float]) -> dict:
    """Every plan of ``plan_keys`` (policy|mode) plus the hindsight plan, at every budget share,
    headline elasticity and restoration model, Phase 6 main run (truth = model hours)."""
    from outage.decision import optimizer as opt
    from outage.decision.damage import DamageParams, coefficients, local_crews
    from outage.decision.inputs import hours_at
    from outage.decision.oracle import oracle_allocation

    dcfg, h = load_decision(), load_report().headline
    e, g, delta = h.elasticity, dcfg.restoration_peak_grid, dcfg.recourse_value
    p = DamageParams(e, consts["customers_per_crew"], consts["local_capacity"])
    L = local_crews(st.customers, p)
    curves = st.curves[h.restoration]
    need = float(st.median_peak @ st.customers) / p.customers_per_crew
    h_true = hours_at(curves, st.true_peak, g)
    A_true = coefficients(st.true_peak, st.customers, h_true, p)
    A_pol = {}
    for key in plan_keys:
        pol = key.split("|")[0]
        if pol != "wait_and_see" and pol not in A_pol:
            X = st.peaks[pol]
            A_pol[pol] = coefficients(X, st.customers, hours_at(curves, X, g), p)

    out = {"need_crews": need, "local_crews": L, "by_share": {}}
    for share in shares:
        B = share * need
        made = {ORACLE: (oracle_allocation(A_true, L, B, e), 0.0)}
        for key in plan_keys:
            pol, mode = key.split("|")
            if pol == "wait_and_see":
                made[key] = (np.zeros(st.n), B)
            elif mode == "prepositioned":
                made[key] = (opt.allocate(A_pol[pol], L, B, e), 0.0)
            else:
                plan = opt.allocate_recourse(A_pol[pol], L, B, e, delta)
                made[key] = (plan.x, plan.reserve)
        res = {}
        for key, (x, z) in made.items():
            u, sent, hours, ch = plan_detail(
                x, z, A_true, L, h_true, st.true_peak, st.customers, p, delta
            )
            D = opt.realized_damage(x, z, A_true, L, e, delta)
            if not np.isclose(ch.sum(), D, rtol=1e-9, atol=1e-6):
                raise AssertionError(f"{st.storm_id} {key}: customer-hours {ch.sum()} != {D}")
            res[key] = {
                "x": x,
                "reserve": float(z),
                "u": u,
                "sent": sent,
                "hours": hours,
                "ch": ch,
                "damage": D,
            }
        d_or = res[ORACLE]["damage"]
        for v in res.values():
            v["regret_pct"] = 100 * max(v["damage"] - d_or, 0.0) / d_or if d_or > 0 else 0.0
        out["by_share"][share] = {"budget": B, "plans": res}
    return out


def _worker(args):
    st, consts, plan_keys, shares = args
    return st.storm_id, storm_plans(st, consts, plan_keys, shares)


def regret_pct(regret_raw, oracle_damage) -> np.ndarray:
    """Phase 6's regret % of the hindsight plan from the stored raw gap (negative gaps -> 0)."""
    raw, d = np.asarray(regret_raw, float), np.asarray(oracle_damage, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, 100 * np.maximum(raw, 0.0) / d, 0.0)


def stored_regret(block: str) -> pd.DataFrame:
    """Phase 6 main-run rows at the headline elasticity / restoration (budget shares)."""
    dcfg, h = load_decision(), load_report().headline
    reg = pd.read_parquet(paths.METRICS_DIR / f"decision_regret_{block}.parquet")
    m = (
        (reg["run"] == "main")
        & (reg["budget_kind"] == "share")
        & np.isclose(reg["elasticity"], h.elasticity)
        & (reg["restoration"] == h.restoration)
        & np.isclose(reg["lambda_mult"], 1.0)
        & np.isclose(reg["delta"], dcfg.recourse_value)
        & (reg["truth"] == "model")
    )
    r = reg[m].copy()
    r["key"] = r["policy"].astype(str) + "|" + r["mode"].astype(str)
    r["regret_pct"] = regret_pct(r["regret_raw"].to_numpy(), r["oracle_damage"].to_numpy())
    return r.set_index(["storm_id", "budget", "key"])[
        ["regret_pct", "reserve_share", "oracle_damage", "budget_crews"]
    ]


def check_plans(plans: dict, stored: pd.DataFrame, rtol: float, atol: float) -> dict:
    """Compare every recomputed plan with the stored Phase 6 row (regret %, reserve share,
    budget, hindsight damage), with the Phase 7 crew-map rule ``isclose(rtol, atol)``. Collects
    every gap; raises listing the worst ones if any is outside the tolerance."""
    rows, bad = [], []
    for sid, sp in plans.items():
        for share, blk in sp["by_share"].items():
            d_or = blk["plans"][ORACLE]["damage"]
            for key, v in blk["plans"].items():
                if key == ORACLE:
                    continue
                try:
                    row = stored.loc[(sid, share, key)]
                except KeyError as err:
                    raise KeyError(f"no stored Phase 6 row for {sid} {share} {key}") from err
                rs = v["reserve"] / blk["budget"] if blk["budget"] > 0 else 0.0
                gap = abs(v["regret_pct"] - row["regret_pct"])
                rows.append((gap, abs(rs - row["reserve_share"])))
                ok = (
                    np.isclose(v["regret_pct"], row["regret_pct"], rtol=rtol, atol=atol)
                    and np.isclose(rs, row["reserve_share"], rtol=rtol, atol=atol)
                    and np.isclose(d_or, row["oracle_damage"], rtol=rtol)
                    and np.isclose(blk["budget"], row["budget_crews"], rtol=1e-9)
                )
                if not ok:
                    bad.append(
                        (gap, f"{sid} share {share} {key}: regret {v['regret_pct']:.8f} vs "
                         f"stored {row['regret_pct']:.8f}, reserve share {rs:.6f} vs "
                         f"{row['reserve_share']:.6f}")
                    )  # fmt: skip
    if bad:
        worst = "\n".join(m for _, m in sorted(bad, reverse=True)[:10])
        raise AssertionError(f"{len(bad)} of {len(rows)} plans differ from Phase 6:\n{worst}")
    g = np.array(rows) if rows else np.zeros((0, 2))
    return {
        "plans_checked": len(rows),
        "max_abs_regret_gap_pct": float(g[:, 0].max()) if len(g) else 0.0,
        "plans_with_regret_gap_over_1e-9_pct": int((g[:, 0] > 1e-9).sum()),
        "max_abs_reserve_share_gap": float(g[:, 1].max()) if len(g) else 0.0,
    }


# ---------------------------------------------------------------------------------- storms


def storm_series(storm_id: str, fips: list[str], peak_time: dict, scale: int) -> dict:
    """Actual outage every 15 minutes over the storm window, and each county's peak slot: Phase
    1's peak time (``labels.parquet``), searched from the label start to a few hours after the
    storm's last event, not over the whole window (later, unrelated outages)."""
    from outage.viz.animate import load_storm

    pb = load_storm(storm_id, fips)
    t = pb.frac.index
    peaks, at_peak = [], []
    for f in fips:
        k = slot_at(t, peak_time.get(f))
        peaks.append(k)
        at_peak.append(np.nan if k is None else pb.frac[f].iloc[k])
    return {
        "t0": t[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "step_min": 15,
        "n": len(t),
        "first_event": pb.first_event.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_event": pb.last_event.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frac": [encode_series(pb.frac[f].to_numpy(float), scale) for f in fips],
        "peak_slot": peaks,
        "_at_peak": np.asarray(at_peak, float),
    }


def storm_record(st, sp: dict, series: dict, year: int, plan_keys, family: str, noaa) -> dict:
    """The per-storm file's content."""
    taus = list(st.taus)
    tot = st.peaks["dist_copula"] @ st.customers  # storm-total customers out, per scenario
    q_tot = np.quantile(tot, taus)
    plans = {}
    for share, blk in sp["by_share"].items():
        plans[str(share)] = {
            "budget": _r(blk["budget"], 3),
            "plans": {
                k: {
                    "x": _r(v["x"], 3),
                    "reserve": _r(v["reserve"], 3),
                    "sent": _r(v["sent"], 3),
                    "u": _r(v["u"], 3),
                    "hours": _r(v["hours"], 2),
                    "ch": _r(v["ch"], 0),
                    "damage": _r(v["damage"], 0),
                    "regret_pct": _r(v["regret_pct"], 4),
                }
                for k, v in blk["plans"].items()
            },
        }
    out = st.true_peak * st.customers
    return {
        "id": st.storm_id,
        "year": year,
        "type": st.storm_type,
        "family": family,
        "noaa": noaa,
        "counties": {
            "fips": [str(f) for f in st.fips],
            "customers": _r(st.customers, 0),
            "actual_peak": _r(st.true_peak, 5),
            "actual_out": _r(out, 0),
            "q": [_r(st.quantiles[:, j], 5) for j in range(len(taus))],
            "lgbm": _r(st.peaks["point_lgbm"][0], 5),
            "local_crews": _r(sp["local_crews"], 3),
        },
        "taus": taus,
        "total": {
            "actual_out": _r(out.sum(), 0),
            "q": _r(q_tot, 0),
            "lgbm": _r(st.peaks["point_lgbm"][0] @ st.customers, 0),
        },
        "need_crews": _r(sp["need_crews"], 3),
        "series": {k: v for k, v in series.items() if not k.startswith("_")},
        "plans": plans,
        "plan_keys": [ORACLE, *plan_keys],
    }


def index_row(rec: dict, headline_share: float) -> dict:
    s = rec["series"]
    states = sorted({STATE_ABBR[f[:2]] for f in rec["counties"]["fips"]})
    head = rec["plans"][str(headline_share)]["plans"]
    return {
        "id": rec["id"],
        "year": rec["year"],
        "states": states,
        "type": rec["type"],
        "family": rec["family"],
        "start": s["first_event"],
        "end": s["last_event"],
        "n": len(rec["counties"]["fips"]),
        "out": rec["total"]["actual_out"],
        "pred_med": rec["total"]["q"][rec["taus"].index(0.5)],
        "regret": {k: v["regret_pct"] for k, v in head.items()},
        "damage": {k: v["damage"] for k, v in head.items()},
        "max_wind_kt": rec["noaa"]["max_wind_kt"],
    }


# ---------------------------------------------------------------------------------- results

# Phase 7's money-chart comparisons (model, reference), as the app's story page quotes them.
MONEY_PAIRS = [
    ("dist_copula|prepositioned", "point_median|prepositioned"),
    ("dist_copula|prepositioned", "point_lgbm|prepositioned"),
    ("dist_copula|recourse", "wait_and_see|recourse"),
]


def _headline_rows(d: pd.DataFrame) -> pd.DataFrame:
    dcfg, h = load_decision(), load_report().headline
    m = (
        (d["run"] == "main")
        & (d["budget_kind"] == "share")
        & np.isclose(d["elasticity"], h.elasticity)
        & (d["restoration"] == h.restoration)
        & np.isclose(d["lambda_mult"], 1.0)
        & np.isclose(d["delta"], dcfg.recourse_value)
        & (d["truth"] == "model")
    )
    return d[m]


def results_summary(blocks: list[str]) -> dict:
    """Phase 7 levels (total regret %, 95% storm interval) and money-chart gaps per budget share,
    copied from results/metrics/eval_{levels,gaps}_{val,test}.parquet (nothing recomputed)."""
    out = {}
    for b in blocks:
        lv = _headline_rows(pd.read_parquet(paths.METRICS_DIR / f"eval_levels_{b}.parquet"))
        gp = _headline_rows(pd.read_parquet(paths.METRICS_DIR / f"eval_gaps_{b}.parquet"))
        levels = [
            {"plan": r.name_, "share": float(r.budget), "pct": _r(r.total_regret_pct, 2),
             "lo": _r(r.lo, 2), "hi": _r(r.hi, 2)}
            for r in lv.rename(columns={"name": "name_"}).itertuples()
        ]  # fmt: skip
        gaps = []
        for model, ref in MONEY_PAIRS:
            g = gp[(gp["model"] == model) & (gp["reference"] == ref)].sort_values("budget")
            if g.empty:
                raise KeyError(f"no stored Phase 7 gap for {model} vs {ref} ({b})")
            gaps += [
                {"model": model, "reference": ref, "share": float(r.budget),
                 "rel": _r(r.rel_pct, 2), "lo": _r(r.rel_lo, 2), "hi": _r(r.rel_hi, 2),
                 "verdict": str(r.verdict)}
                for r in g.itertuples()
            ]  # fmt: skip
        out[str(BLOCK_YEAR[b])] = {
            "n_storms": int(lv["n_storms"].iloc[0]),
            "levels": levels,
            "gaps": gaps,
        }
    return out


# ---------------------------------------------------------------------------------- geometry


def _round_geom(geom, nd: int):
    import shapely

    return shapely.transform(geom, lambda xy: np.round(xy, nd))


def _feature(geom, props: dict, nd: int) -> dict:
    from shapely.geometry import mapping

    return {"type": "Feature", "properties": props, "geometry": mapping(_round_geom(geom, nd))}


def county_geojson(tol: float, nd: int) -> dict:
    from outage.data.reference import load_counties

    ref = pd.read_parquet(paths.COUNTY_REF).set_index("fips")
    g = load_counties().to_crs(4326)
    feats = []
    for f, geom in zip(g["fips"], g.geometry, strict=True):
        props = {
            "fips": f,
            "name": str(ref.at[f, "name"]),
            "state": STATE_ABBR[f[:2]],
            "customers": int(ref.at[f, "total_customers"]),
        }
        feats.append(_feature(geom.simplify(tol, preserve_topology=True), props, nd))
    return {"type": "FeatureCollection", "features": feats}


def state_geojson(tol_states: float, tol_study: float, nd: int) -> dict:
    """All 50 states + DC from the TIGER county file (dissolved); NJ, NY and PA from the study
    counties at the county map's detail."""
    import geopandas as gpd

    from outage.data.reference import load_counties

    us = gpd.read_file(paths.TIGER_COUNTY_SHP, columns=["STATEFP"])
    us = us[us["STATEFP"].isin(STATE_NAMES)]
    states = us.dissolve(by="STATEFP").to_crs(4326)
    study = load_counties().to_crs(4326)
    study["STATEFP"] = study["fips"].str[:2]
    study = study.dissolve(by="STATEFP")
    feats = []
    for sf, geom in states.geometry.items():
        modelled = sf in STATE_ABBR
        geom = study.geometry[sf] if modelled else geom
        tol = tol_study if modelled else tol_states
        props = {
            "fips": sf,
            "name": STATE_NAMES[sf],
            "abbr": STATE_ABBR.get(sf),
            "modelled": modelled,
        }
        feats.append(_feature(geom.simplify(tol, preserve_topology=True), props, nd))
    return {"type": "FeatureCollection", "features": feats}


# ---------------------------------------------------------------------------------- main


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True).stdout

    return {
        "commit": run("rev-parse", "HEAD").strip(),
        "dirty": bool(run("status", "--porcelain").strip()),
    }


def export(blocks: list[str], out_dir: Path = OUT_DIR, processes: int | None = None, log=print):
    import multiprocessing as mp
    import os

    from outage.decision.inputs import load_block

    dcfg, rep, demo = load_decision(), load_report(), load_demo()
    plan_keys = [p.key for p in demo.plans]
    shares = list(dcfg.budget_shares)
    family_of = {t: fam for fam, ts in rep.storm_families.items() for t in ts}
    storms_meta = pd.read_parquet(paths.STORMS).set_index("storm_id")
    lab = pd.read_parquet(
        paths.INTERIM_DIR / "labels.parquet", columns=["storm_id", "fips", "peak_time"]
    )
    peak_times = {
        sid: dict(zip(g["fips"], g["peak_time"], strict=True)) for sid, g in lab.groupby("storm_id")
    }
    index, checks, sizes, peak_gaps = [], {}, 0, []
    processes = processes or max(1, (os.cpu_count() or 2) - 1)

    for block in blocks:
        t0 = time.perf_counter()
        storms, consts = load_block(block, log=log)
        log(
            f"{block}: recomputing {len(storms)} storms x {len(shares)} budget shares x "
            f"{len(plan_keys) + 1} plans on {processes} processes ..."
        )
        jobs = [(st, consts, plan_keys, shares) for st in sorted(storms, key=lambda s: -s.n)]
        plans = {}
        if processes == 1:
            plans = dict(map(_worker, jobs))
        else:
            with mp.get_context("spawn").Pool(processes) as pool:
                for i, (sid, sp) in enumerate(pool.imap_unordered(_worker, jobs, chunksize=1)):
                    plans[sid] = sp
                    if (i + 1) % 50 == 0:
                        log(f"  {i + 1}/{len(jobs)} storms ({time.perf_counter() - t0:.0f}s)")
        checks[block] = check_plans(
            plans, stored_regret(block), demo.check_rtol, demo.check_atol_pct
        )
        log(f"{block}: check vs stored Phase 6 regret passed: {checks[block]}")

        for st in storms:
            sid = st.storm_id
            fips = [str(f) for f in st.fips]
            series = storm_series(sid, fips, peak_times.get(sid, {}), demo.series_basis_points)
            gp = series["_at_peak"]
            ok = ~np.isnan(gp)
            gap = np.abs(gp[ok] - st.true_peak[ok])
            if (~ok).any() or (gap > 1e-9).any():
                raise AssertionError(
                    f"{sid}: outage series at Phase 1's peak time differs from the panel's peak "
                    f"(missing {int((~ok).sum())}, max gap {gap.max() if gap.size else 0:.3g})"
                )
            peak_gaps.append(gap)
            m = storms_meta.loc[sid]
            noaa = {
                "event_types": str(m["event_types"]),
                "n_events": int(m["n_events"]),
                "max_wind_kt": _r(m["max_wind_kt"], 0),
                "damage_property_usd": _r(m["damage_property_usd"], 0),
            }
            rec = storm_record(
                st,
                plans[sid],
                series,
                BLOCK_YEAR[block],
                plan_keys,
                family_of.get(st.storm_type, "other"),
                noaa,
            )
            sizes += _dump(rec, out_dir / "storms" / f"{sid}.json")
            index.append(index_row(rec, rep.headline.budget))
        log(f"{block}: {len(storms)} storm files written ({time.perf_counter() - t0:.0f}s)")

    gaps = np.concatenate(peak_gaps) if peak_gaps else np.array([])
    log("geometry: counties, states ...")
    sizes += _dump(
        county_geojson(demo.simplify_counties_deg, demo.coord_decimals),
        out_dir / "geo" / "counties.json",
    )
    sizes += _dump(
        state_geojson(demo.simplify_states_deg, demo.simplify_counties_deg, demo.coord_decimals),
        out_dir / "geo" / "states.json",
    )
    sizes += _dump(results_summary(blocks), out_dir / "results.json")
    index.sort(key=lambda r: r["start"])
    sizes += _dump(index, out_dir / "storms.json")
    manifest = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": _git(),
        "config_hash": {
            "decision": config_hash(dcfg),
            "report": config_hash(rep),
            "demo": config_hash(demo),
        },
        "headline": {
            "elasticity": rep.headline.elasticity,
            "budget_share": rep.headline.budget,
            "restoration": rep.headline.restoration,
            "recourse_value": dcfg.recourse_value,
        },
        "budget_shares": shares,
        "plans": [
            {
                "key": ORACLE,
                "label": "Hindsight plan",
                "note": "knows the actual outage; regret is measured against it",
            }
        ]
        + [p.model_dump() for p in demo.plans],
        "years": {
            str(BLOCK_YEAR[b]): ("test year (held out)" if b == "test" else "validation year")
            for b in blocks
        },
        "families": rep.storm_families,
        "n_storms": {
            str(BLOCK_YEAR[b]): sum(r["year"] == BLOCK_YEAR[b] for r in index) for b in blocks
        },
        "checks": {
            **checks,
            "series_at_peak_time_vs_panel_peak": {
                "counties": int(gaps.size),
                "max_abs": _r(gaps.max() if gaps.size else np.nan, 6),
            },
        },
        "series_basis_points": demo.series_basis_points,
        "bytes": sizes,
    }
    _dump(manifest, out_dir / "manifest.json")
    log(f"wrote {out_dir} ({sizes / 1e6:.1f} MB before compression)")
    log(json.dumps(manifest["checks"], indent=1))
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", nargs="+", default=None, choices=sorted(BLOCK_YEAR))
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    export(a.blocks or load_demo().blocks, a.out, a.processes)


if __name__ == "__main__":
    main()
