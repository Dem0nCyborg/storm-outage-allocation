"""Phase 0 tests: the project skeleton is wired correctly.
(`make test` must pass on the empty project -- pytest fails with 'no tests collected' otherwise.)"""

import duckdb
import pandas as pd

from outage import paths
from outage.config import config_hash, load_base, load_targets
from outage.data.download_eaglei import convert_one
from outage.data.download_noaa import latest_files_by_year


def test_configs_load_and_validate():
    base = load_base()
    targets = load_targets()
    assert base.study.state_fips == ["34", "36", "42"]
    assert base.study.years == list(range(2019, 2025))
    assert targets.forecast_lead_time_hours == 24


def test_lead_time_not_longer_than_pad():
    """Features come from the pre-storm pad, so the pad must cover the lead time."""
    t = load_targets()
    assert t.storm_window.pad_before_hours >= t.forecast_lead_time_hours


def test_config_hash_is_stable():
    assert config_hash(load_base(), load_targets()) == config_hash(load_base(), load_targets())


def test_paths_live_inside_repo():
    for p in [paths.DATA_DIR, paths.RESULTS_DIR, paths.CONFIG_DIR]:
        assert paths.ROOT in p.parents


def test_noaa_picks_newest_file_per_year():
    html = (
        "StormEvents_details-ftp_v1.0_d2020_c20230101.csv.gz "
        "StormEvents_details-ftp_v1.0_d2020_c20240620.csv.gz "
        "StormEvents_details-ftp_v1.0_d2019_c20220101.csv.gz "
        "StormEvents_fatalities-ftp_v1.0_d2020_c20240620.csv.gz "
        "StormEvents_details-ftp_v1.0_d1999_c20220101.csv.gz"
    )
    got = latest_files_by_year(html, [2019, 2020])
    assert got == {
        2019: "StormEvents_details-ftp_v1.0_d2019_c20220101.csv.gz",
        2020: "StormEvents_details-ftp_v1.0_d2020_c20240620.csv.gz",
    }


def test_eaglei_convert_pads_fips_and_normalizes(tmp_path):
    csv = tmp_path / "eaglei_outages_2020.csv"
    pd.DataFrame(
        {
            "fips_code": [1001, 34025, 34025],
            "county": ["Autauga", "Monmouth", "Monmouth"],
            "state": ["Alabama", "New Jersey", "New Jersey"],
            "sum": [5, 120000, 98000],
            "run_start_time": ["2020-08-04 18:00:00", "2020-08-04 18:00:00", "2020-08-04 18:15:00"],
        }
    ).to_csv(csv, index=False)

    rep = convert_one(csv, tmp_path, duckdb.connect())
    out = pd.read_parquet(tmp_path / "eaglei_2020.parquet")

    assert rep["rows"] == 3 and rep["null_time"] == 0 and rep["null_customers"] == 0
    assert list(out.columns) == [
        "fips_code",
        "county",
        "state",
        "customers_out",
        "run_start_time",
        "year",
        "total_customers",
    ]
    assert out.total_customers.isna().all()  # absent in this release -> NULL padded
    assert out.fips_code.tolist() == ["01001", "34025", "34025"]  # zero-padded strings
    assert out.customers_out.max() == 120000


def test_eaglei_convert_accepts_renamed_customer_column(tmp_path):
    csv = tmp_path / "eaglei_outages_2023.csv"
    pd.DataFrame(
        {
            "fips_code": [34003],
            "county": ["Bergen"],
            "state": ["New Jersey"],
            "customers_out": [7],
            "total_customers": [350000],
            "run_start_time": ["2023-01-01 00:00:00"],
        }
    ).to_csv(csv, index=False)
    rep = convert_one(csv, tmp_path, duckdb.connect())
    out = pd.read_parquet(tmp_path / "eaglei_2023.parquet")
    assert rep["customer_col"] == "customers_out"
    assert pd.api.types.is_integer_dtype(out.total_customers)
    assert out.total_customers.tolist() == [350000]
