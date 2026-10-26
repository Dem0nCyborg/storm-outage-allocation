"""Phase 1.7 -- features for every (storm, county). Three groups, by when they are known:

  county_*   static county attributes (location, size, customers, density)
  hist_*     outage history and current state, using ONLY grid slots strictly before
             issue_time (the lead-time rule; tests/test_leakage.py enforces it)
  pre_*      observed weather strictly before issue_time (pressure trend, recent rain, ...)
  fc_*       the "perfect forecast": observed weather from issue_time to last event end + 6h,
             plus the storm type. Dropped as a group in the pre-storm-only comparison model.
  cal_*      calendar (month, day of year, hour) at issue_time

Deliberately NOT features (leakage): whether the county is in the NOAA footprint, NOAA event
counts, magnitudes and damage estimates. NOAA reports are filed after the fact and many
Thunderstorm Wind reports literally describe downed power lines.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

SLOTS_PER_HOUR = 4
SLOTS_PER_DAY = 96
HIST_DAYS = 365
FREEZING_C = 0.5  # precipitation at or below this temperature counts as freezing / frozen
GUST_THRESHOLDS_KT = (35, 50)


# ---------------------------------------------------------------- outage history (grid)
def history_features(vals: np.ndarray, issue_idx: int, customers: int) -> dict:
    """Features from the county's 15-min series using vals[:issue_idx] only.

    issue_idx < 0 means the storm was issued before the series starts (e.g. Dec 31, 2018 for a
    Jan 1, 2019 event): there is no history. Without the clamp, vals[0:-74] would silently take
    almost the WHOLE series -- i.e. the future.
    """
    issue_idx = max(issue_idx, 0)
    lo = max(0, issue_idx - HIST_DAYS * SLOTS_PER_DAY)
    past = vals[lo:issue_idx] / customers
    out = {"hist_days_available": len(past) / SLOTS_PER_DAY}
    if len(past) == 0 or np.isnan(past).all():
        return out | {
            "hist_mean_frac_365d": np.nan,
            "hist_p99_frac_365d": np.nan,
            "hist_daily_max_std_365d": np.nan,
            "hist_now_frac": np.nan,
            "hist_max_frac_24h": np.nan,
            "hist_missing_frac_365d": 1.0,
        }
    n_days = len(past) // SLOTS_PER_DAY
    daily = (
        past[len(past) - n_days * SLOTS_PER_DAY :].reshape(n_days, SLOTS_PER_DAY)
        if n_days
        else None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN days are expected
        daily_max = np.nanmax(daily, axis=1) if daily is not None else np.array([np.nan])
    last_day = past[-SLOTS_PER_DAY:]
    recent = past[~np.isnan(past)]
    return out | {
        "hist_mean_frac_365d": float(np.nanmean(past)),
        "hist_p99_frac_365d": float(np.nanquantile(past, 0.99)),
        "hist_daily_max_std_365d": float(np.nanstd(daily_max)) if n_days > 1 else np.nan,
        "hist_now_frac": float(recent[-1]) if len(recent) else np.nan,  # last value before issue
        "hist_max_frac_24h": float(np.nanmax(last_day)) if (~np.isnan(last_day)).any() else np.nan,
        "hist_missing_frac_365d": float(np.isnan(past).mean()),
    }


def past_storm_features(rows: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
    """For each (storm, county) in `rows`, summarise this county's EARLIER storms whose label
    window had already ended by issue_time (so their outcome was known).

    rows: storm_id, fips, issue_time. past: fips, label_end, peak_frac (usable rows only)."""
    out = []
    by_fips = {f: g.sort_values("label_end") for f, g in past.groupby("fips")}
    for sid, f, t in zip(rows["storm_id"], rows["fips"], rows["issue_time"], strict=True):
        g = by_fips.get(f)
        if g is None:
            known = g
        else:
            known = g[(g["label_end"] < t) & (g["label_end"] >= t - pd.Timedelta(days=3 * 365))]
        n = 0 if known is None else len(known)
        out.append(
            {
                "storm_id": sid,
                "fips": f,
                "hist_n_storms_3y": n,
                "hist_storm_peak_mean_3y": known["peak_frac"].mean() if n else np.nan,
                "hist_storm_peak_max_3y": known["peak_frac"].max() if n else np.nan,
            }
        )
    return pd.DataFrame(out)


# ---------------------------------------------------------------- weather
def weather_features(w: pd.DataFrame, issue: pd.Timestamp, fc_end: pd.Timestamp) -> dict:
    """w: hourly weather for one county indexed by UTC hour (from the Open-Meteo cache).

    pre_*: hours in [issue - 72h, issue)   -- observed before the prediction
    fc_*:  hours in [issue, fc_end]        -- the perfect-forecast group
    """
    pre = w.loc[(w.index >= issue - pd.Timedelta(hours=72)) & (w.index < issue)]
    fc = w.loc[(w.index >= issue) & (w.index <= fc_end)]
    out: dict = {}

    last24 = pre.loc[pre.index >= issue - pd.Timedelta(hours=24)]
    if len(last24):  # need at least the last day before issue time
        p = pre["surface_pressure"]
        out |= {
            "pre_pressure_last": p.iloc[-1],
            "pre_pressure_change_24h": p.iloc[-1] - last24["surface_pressure"].iloc[0],
            "pre_max_gust_24h": last24["wind_gusts_10m"].max(),
            "pre_precip_72h": pre["precipitation"].sum(),
            "pre_snow_72h": pre["snowfall"].sum(),
            "pre_temp_last": pre["temperature_2m"].iloc[-1],
            "pre_soil_moisture_last": pre["soil_moisture_0_to_7cm"].iloc[-1],
            "pre_weather_hours": len(pre),
        }
    if len(fc):
        frz = fc["temperature_2m"] <= FREEZING_C
        out |= {
            "fc_max_gust": fc["wind_gusts_10m"].max(),
            "fc_max_wind": fc["wind_speed_10m"].max(),
            "fc_mean_wind": fc["wind_speed_10m"].mean(),
            **{
                f"fc_hours_gust_ge_{k}kt": int((fc["wind_gusts_10m"] >= k).sum())
                for k in GUST_THRESHOLDS_KT
            },
            "fc_total_precip": fc["precipitation"].sum(),
            "fc_max_precip_1h": fc["precipitation"].max(),
            "fc_total_snow": fc["snowfall"].sum(),
            # liquid precipitation at/below freezing (ice accretion). Open-Meteo snowfall is cm;
            # 7 cm of snow = 10 mm water equivalent.
            "fc_freezing_precip": max(
                0.0,
                fc.loc[frz, "precipitation"].sum() - fc.loc[frz, "snowfall"].sum() * 10 / 7,
            ),
            "fc_min_temp": fc["temperature_2m"].min(),
            "fc_min_pressure": fc["surface_pressure"].min(),
            "fc_pressure_drop": fc["surface_pressure"].iloc[0] - fc["surface_pressure"].min(),
            "fc_soil_moisture_max": fc["soil_moisture_0_to_7cm"].max(),
            "fc_weather_hours": len(fc),
        }
    return out


def calendar_features(issue: pd.Series) -> pd.DataFrame:
    doy = issue.dt.dayofyear
    return pd.DataFrame(
        {
            "cal_month": issue.dt.month,
            "cal_doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "cal_doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "cal_hour": issue.dt.hour,
            "cal_year": issue.dt.year,
        },
        index=issue.index,
    )
