"""Download NOAA Storm Events *details* files for the study years.

NOAA file names embed a creation date that changes when they republish, e.g.
    StormEvents_details-ftp_v1.0_d2020_c20240620.csv.gz
so we list the directory and pick the newest file per year instead of hard-coding names.

Usage:  uv run python -m outage.data.download_noaa
"""

from __future__ import annotations

import re

import requests
from tqdm import tqdm

from outage.config import load_base
from outage.paths import NOAA_RAW, ensure_dirs

_PATTERN = re.compile(r"StormEvents_details-ftp_v1\.0_d(\d{4})_c(\d{8})\.csv\.gz")


def latest_files_by_year(listing_html: str, years: list[int]) -> dict[int, str]:
    """From the directory listing HTML, return {year: newest filename}."""
    best: dict[int, tuple[str, str]] = {}
    for fname, year, created in {
        (m.group(0), m.group(1), m.group(2)) for m in _PATTERN.finditer(listing_html)
    }:
        y = int(year)
        if y in years and (y not in best or created > best[y][1]):
            best[y] = (fname, created)
    return {y: f for y, (f, _) in sorted(best.items())}


def _download(url: str, dest) -> None:
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def main() -> None:
    cfg = load_base()
    ensure_dirs()
    base = cfg.downloads.noaa_base_url
    listing = requests.get(base, timeout=60)
    listing.raise_for_status()
    files = latest_files_by_year(listing.text, cfg.study.years)

    missing = sorted(set(cfg.study.years) - set(files))
    if missing:
        raise SystemExit(f"No NOAA details file found for years: {missing}")

    for year, fname in tqdm(files.items(), desc="NOAA"):
        dest = NOAA_RAW / fname
        if dest.exists():
            continue
        # remove an older version for the same year if NOAA republished
        for old in NOAA_RAW.glob(f"StormEvents_details-ftp_v1.0_d{year}_c*.csv.gz"):
            old.unlink()
        _download(base + fname, dest)

    print(f"NOAA: {len(files)} files in {NOAA_RAW}")


if __name__ == "__main__":
    main()
