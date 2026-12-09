"""The parquet cache of the price panel: one directory per download, one file per year."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from residarb.config import StudyConfig
from residarb.data.schema import Panel, empty_rows, validate_panel
from residarb.data.yahoo import YFinanceSource, from_config

MANIFEST = "manifest.json"


def get_source(cfg: StudyConfig) -> YFinanceSource:
    return from_config(cfg)


def processed_dir(cfg: StudyConfig) -> Path:
    return Path(cfg.data.cache_dir).parent / "processed" / "yfinance"


def read_manifest(directory: Path) -> dict[str, Any] | None:
    path = directory / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


def _request(source: YFinanceSource, start: date, end: date | None) -> dict[str, Any]:
    return {
        "source": source.name,
        "fingerprint": source.fingerprint(),
        "start": start.isoformat(),
        "end": None if end is None else end.isoformat(),
    }


def _matches(manifest: dict[str, Any] | None, request: dict[str, Any]) -> bool:
    return manifest is not None and all(manifest.get(k) == v for k, v in request.items())


def find_cache(
    source: YFinanceSource, start: date, end: date | None, cache_dir: str | Path
) -> Path | None:
    """The newest complete cached download that matches the request."""
    root = Path(cache_dir) / source.name
    if not root.is_dir():
        return None
    request = _request(source, start, end)
    for directory in sorted((d for d in root.iterdir() if d.is_dir()), reverse=True):
        manifest = read_manifest(directory)
        if _matches(manifest, request) and manifest.get("complete"):
            return directory
    return None


def _year_file(directory: Path, year: int) -> Path:
    return directory / f"rows_{year}.parquet"


def _read(directory: Path, columns: list[str] | None) -> Panel:
    manifest = read_manifest(directory)
    frames = [
        pd.read_parquet(_year_file(directory, int(year)), columns=columns)
        for year in sorted(manifest["rows_per_year"])
    ]
    return Panel(rows=pd.concat(frames, ignore_index=True) if frames else empty_rows())


def load_or_fetch(
    source: YFinanceSource,
    start: date,
    end: date | None,
    cache_dir: str | Path,
    *,
    columns: list[str] | None = None,
) -> Panel:
    """The panel from the cache, downloading it first if needed.

    The download is written one calendar year at a time with the manifest updated after
    each, so an interrupted pull resumes where it stopped.
    """
    hit = find_cache(source, start, end, cache_dir)
    if hit is not None:
        return _read(hit, columns)

    request = _request(source, start, end)
    vintage = source.vintage()
    last = source.last_date() if end is None else min(end, source.last_date())
    if last < start:
        raise ValueError(f"{source.name}: no data between {start} and {last}")
    directory = Path(cache_dir) / source.name / vintage
    directory.mkdir(parents=True, exist_ok=True)

    previous = read_manifest(directory)
    rows_per_year = dict(previous["rows_per_year"]) if _matches(previous, request) else {}
    manifest = {**request, "vintage": vintage, "last_date": last.isoformat()}
    for year in range(start.year, last.year + 1):
        if str(year) in rows_per_year and _year_file(directory, year).exists():
            continue
        rows = source.fetch_rows(max(start, date(year, 1, 1)), min(last, date(year, 12, 31)))
        validate_panel(rows)
        rows.to_parquet(_year_file(directory, year), index=False)
        rows_per_year[str(year)] = len(rows)
        write_manifest(directory, manifest, rows_per_year, complete=False)
    write_manifest(directory, manifest, rows_per_year, complete=True)
    return _read(directory, columns)


def write_manifest(
    directory: Path, manifest: dict[str, Any], rows_per_year: dict[str, int], *, complete: bool
) -> None:
    record = {
        **manifest,
        "rows_per_year": dict(sorted(rows_per_year.items())),
        "complete": complete,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (directory / MANIFEST).write_text(json.dumps(record, indent=2))
