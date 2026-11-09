"""Visualization: color bins, missing data never drawn as zero, playback data, SHAP additivity,
and that every figure renders. Synthetic data, so these run without data/."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from shapely.geometry import MultiPolygon, Polygon, box  # noqa: E402

from outage import paths  # noqa: E402
from outage.viz import animate, importance, maps, style  # noqa: E402

needs_grid = pytest.mark.skipif(
    not (paths.GRID_DIR / "grid_2020.parquet").exists(), reason="run `make data` first"
)


def _geo():
    return gpd.GeoDataFrame(
        {
            "fips": ["34001", "34003", "36001"],
            "STATEFP": ["34", "34", "36"],
            "NAME": ["A", "B", "C"],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 2, 2)],
    )


# --------------------------------------------------------------------------- style
def test_fraction_bins_and_missing_values():
    rgba = style.frac_colors([0.0, 0.004, 0.006, 0.07, 0.9, 1.5, np.nan])
    expect = [0, 0, 1, 4, 7, 7]  # bin index per value; >100% clips to the top bin
    for got, k in zip(rgba[:6], expect, strict=True):
        assert tuple(got) == to_rgba(style.FRAC_COLORS[k])
    assert rgba[6][3] == 0  # missing: transparent, the hatch layer marks it
    assert len(style.FRAC_COLORS) == len(style.FRAC_EDGES) - 1 == len(style.FRAC_LABELS) - 1


def test_no_data_is_never_a_blue_shade():
    assert style.NO_DATA_FACE not in style.FRAC_COLORS
    assert style.NOT_IN_STORM not in style.FRAC_COLORS


def _filled(path, points, extent):
    """Render a path in black and report, per point, whether that pixel was filled.
    (Path.contains_point ignores holes in compound paths, so check what is actually drawn.)"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch

    fig, ax = plt.subplots(figsize=(2, 2), dpi=50)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.add_patch(PathPatch(path, facecolor="k", lw=0))
    ax.set_xlim(0, extent)
    ax.set_ylim(0, extent)
    ax.axis("off")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    h, w = img.shape[:2]
    return [img[int(h * (1 - y / extent)), int(w * x / extent)][0] < 128 for x, y in points]


def test_geometry_to_path_keeps_holes_and_parts():
    # both rings counter-clockwise, as source files sometimes have them
    donut = Polygon(box(0, 0, 4, 4).exterior.coords, [box(1, 1, 3, 3).exterior.coords])
    assert _filled(style.geom_to_path(donut), [(0.5, 0.5), (2, 2)], 4) == [True, False]
    two = style.geom_to_path(MultiPolygon([box(0, 0, 1, 1), box(5, 5, 6, 6)]))
    assert _filled(two, [(0.5, 0.5), (5.5, 5.5), (3, 3)], 8) == [True, True, False]


# --------------------------------------------------------------------------- playback
def test_grid_fraction_marks_missing_values_and_missing_rows():
    ts = pd.Timestamp("2020-08-04 12:00")
    grid = pd.DataFrame(
        {
            "fips": ["34001", "34003", "34001"],
            "ts": [ts, ts, ts + animate.SLOT],
            "customers_out": [500.0, np.nan, 0.0],  # 34003 blank; 36001 has no rows at all
        }
    )
    cust = pd.Series({"34001": 1000, "34003": 2000, "36001": 4000})
    frac = animate.grid_fraction(grid, ["34001", "34003", "36001"], cust)
    assert frac.loc[ts, "34001"] == 0.5
    assert np.isnan(frac.loc[ts, "34003"])
    assert frac["36001"].isna().all()
    assert frac.loc[ts + animate.SLOT, "34001"] == 0.0  # a real zero stays zero


def test_frame_times():
    idx = pd.date_range("2020-01-01", periods=12, freq="15min")
    assert list(animate.frame_times(idx, "1h")) == list(idx[::4])
    assert list(animate.frame_times(idx, "15min")) == list(idx)
    for bad in ("10min", "20min"):
        with pytest.raises(ValueError):
            animate.frame_times(idx, bad)


def test_customer_counts_read_naturally():
    assert animate.fmt_customers(2_175_000) == "2.17M customers out"
    assert animate.fmt_customers(6_400) == "6k customers out"
    assert animate.fmt_customers(312) == "312 customers out"
    assert animate.fmt_customers(np.nan) == "no data"


def test_animation_renders(tmp_path):
    geo = _geo()
    idx = pd.date_range("2020-08-04", periods=8, freq="15min")
    frac = pd.DataFrame(np.linspace(0, 0.5, 24).reshape(8, 3), index=idx, columns=geo["fips"])
    frac.iloc[3, 1] = np.nan  # one missing value -> hatched in that frame
    pb = animate.StormPlayback(
        storm_id="test",
        dominant_type="Thunderstorm Wind",
        first_event=idx[2],
        last_event=idx[5],
        frac=frac,
        customers=pd.Series(1000, index=geo["fips"]),
    )
    out = animate.render(pb, geo, step="30min", fps=4, out=tmp_path / "t.gif", fmt="gif")
    assert out.exists() and out.stat().st_size > 0


# --------------------------------------------------------------------------- maps
def _pred():
    return pd.DataFrame(
        {
            "storm_id": ["s1", "s1", "s2"],
            "fips": ["34001", "34003", "34001"],
            "peak_frac": [0.2, 0.01, 0.05],
            "lgbm_full_raw": [0.1, 0.02, 0.05],
            "climatology_mean": [0.03, 0.03, 0.03],
        }
    )


def test_reference_baseline_matches_the_transform():
    assert maps.reference_for("lgbm_full_raw") == "climatology_mean"
    assert maps.reference_for("lgbm_pre_storm_log") == "climatology_median"
    assert maps.reference_for("persistence") is None


def test_largest_storms_by_customers():
    cust = pd.Series({"34001": 1000, "34003": 100_000})
    assert maps.largest_storms(_pred(), cust, 2) == ["s1", "s2"]  # 0.01 x 100k beats 0.05 x 1k


def test_storm_map_renders(tmp_path):
    cust = pd.Series({"34001": 1000, "34003": 2000, "36001": 500})
    fig = maps.storm_comparison("s1", _pred(), _geo(), cust, model="lgbm_full_raw")
    fig.savefig(tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 0
    with pytest.raises(KeyError):
        maps.storm_comparison("nope", _pred(), _geo(), cust)


# --------------------------------------------------------------------------- SHAP
def _booster():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((400, 3)), columns=["fc_max_gust", "hist_now_frac", "cal_hour"])
    y = 2 * X["fc_max_gust"] + rng.normal(0, 0.1, 400)
    m = lgb.LGBMRegressor(n_estimators=40, verbose=-1).fit(X, y)
    return m.booster_, X


def test_shap_values_add_up_to_the_prediction():
    booster, X = _booster()
    shap, base = importance.shap_values(booster, X)
    assert np.allclose(shap.sum(axis=1) + base, booster.predict(X))
    assert shap.abs().mean().idxmax() == "fc_max_gust"


def test_shap_refuses_a_feature_mismatch():
    booster, X = _booster()
    with pytest.raises(ValueError, match="differ"):
        importance.shap_values(booster, X[["hist_now_frac", "fc_max_gust", "cal_hour"]])


def test_importance_plot_renders(tmp_path):
    booster, X = _booster()
    shap, _ = importance.shap_values(booster, X)
    fig = importance.plot(X, shap, "test", "pp", 100.0, top=3)
    fig.savefig(tmp_path / "i.png")
    assert (tmp_path / "i.png").stat().st_size > 0


# --------------------------------------------------------------------------- real data
@needs_grid
def test_isaias_playback_matches_the_phase0_gate():
    geo = animate.load_geometry()
    pb = animate.load_storm("20200804_02", list(geo["fips"]))
    t = pd.Timestamp("2020-08-04 19:00")
    assert pb.frac.loc[t, "34029"] * pb.customers["34029"] == pytest.approx(216_332)  # Ocean NJ
    assert pb.frac.index[0] == pd.Timestamp("2020-08-03 13:00")  # first event - 24h


# --------------------------------------------------------------------------- interactive playback
def _playback(geo):
    idx = pd.date_range("2020-08-04", periods=6, freq="15min")
    frac = pd.DataFrame(0.01, index=idx, columns=list(geo["fips"]))
    frac.iloc[2, 1] = np.nan
    frac.iloc[4, 0] = 0.5
    return animate.StormPlayback(
        storm_id="t1",
        dominant_type="High Wind",
        first_event=idx[1],
        last_event=idx[3],
        frac=frac,
        customers=pd.Series([1000, 2000, 400], index=list(geo["fips"])),
    )


def test_playback_payload_matches_the_data():
    from outage.viz import playback

    geo = _geo()
    data = playback.payload(_playback(geo), geo)
    assert data["n"] == 6 and data["step_min"] == 15 and data["t0"] == "2020-08-04T00:00:00Z"
    by = {c["fips"]: c for c in data["counties"]}
    assert by["34001"]["out"][4] == 500  # 0.5 x 1000 customers
    assert by["34003"]["out"][2] is None  # missing stays missing, never 0
    assert by["36001"]["state"] == "NY" and by["34001"]["customers"] == 1000
    assert all(c["d"].startswith("M") and c["d"].endswith("Z") for c in data["counties"])
    assert data["bins"]["colors"] == style.FRAC_COLORS  # same bins as the static figures


def test_playback_page_is_self_contained(tmp_path):
    import json
    import re

    from outage.viz import playback

    geo = _geo()
    data = playback.payload(_playback(geo), geo)
    data["dominant_type"] = "</script><b>x"  # must not break out of the JSON <script> tag
    html = playback.render_html(data)
    assert "__PAYLOAD__" not in html and "__TITLE__" not in html
    assert not re.search(r"""(src|href)=["']https?://""", html)  # works offline
    blob = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert json.loads(blob.group(1))["dominant_type"] == "</script><b>x"


@needs_grid
def test_isaias_playback_page(tmp_path):
    from outage.viz import playback

    out = playback.write("20200804_02", out_dir=tmp_path)
    assert out.stat().st_size < 1.5e6  # well under the 2 MB pre-commit limit
