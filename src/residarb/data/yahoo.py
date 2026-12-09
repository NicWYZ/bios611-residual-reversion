"""Daily prices from Yahoo Finance.

Adjusted closes give total returns. Yahoo serves almost no stock that has stopped trading,
so a sample built from it holds survivors.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd

from residarb.config import StudyConfig
from residarb.data.schema import MAX_DAILY_RETURN, PANEL_COLUMNS, empty_rows
from residarb.data.universe import build_membership, fetch_sp500_changes, normalise_ticker

RECIPE = "wikipedia_sp500_changes|none"
BATCH_SIZE = 50
RETRIES = 6
BACKOFF_SECONDS = 15.0
PAUSE_SECONDS = 2.0
# Calendar days fetched before a window so its first return has a previous close.
PAD_DAYS = 10


def rate_limited(errors: Mapping[str, object]) -> list[str]:
    """Tickers whose download failed because Yahoo throttled it (``yfinance.download``
    returns such a ticker as an empty column instead of raising)."""
    marks = ("rate limit", "too many requests")
    return sorted(t for t, why in errors.items() if any(m in str(why).lower() for m in marks))


def download_batch(tickers: Sequence[str], start: date, end: date) -> pd.DataFrame:
    import yfinance
    from yfinance import shared

    frame = yfinance.download(
        list(tickers),
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    throttled = rate_limited(shared._ERRORS)
    if throttled:
        raise ConnectionError(f"Yahoo rate limit on {len(throttled)} of {len(tickers)} tickers")
    if not isinstance(frame.columns, pd.MultiIndex):  # a single ticker comes back flat
        frame.columns = pd.MultiIndex.from_product([frame.columns, list(tickers)])
    return frame


def to_canonical(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """A (field, ticker) download as long rows; ``ret`` is the return of the adjusted close,
    ``prc`` the unadjusted close."""
    if frame.empty or "Adj Close" not in frame.columns.get_level_values(0):
        return empty_rows()
    fields: dict[str, pd.DataFrame] = {}
    for name, column in (("adj", "Adj Close"), ("prc", "Close"), ("vol", "Volume")):
        wide = pd.DataFrame(frame[column]).copy()
        wide.columns = [normalise_ticker(str(c)) for c in wide.columns]
        wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index)).tz_localize(None).normalize()
        fields[name] = wide.sort_index().astype("float64")
    adj = fields["adj"].where(fields["adj"] > 0)  # Yahoo's back-adjustment can go negative
    ret = adj / adj.ffill().shift(1) - 1.0
    ret = ret.where(ret <= MAX_DAILY_RETURN)

    long = pd.DataFrame(
        {
            "ret": ret.stack(future_stack=True),
            "prc": fields["prc"].stack(future_stack=True),
            "vol": fields["vol"].stack(future_stack=True),
        }
    )
    long.index.names = ["date", "id"]
    long = long.reset_index()
    long = long.loc[long["prc"].notna() & (long["prc"] > 0)]
    long = long.loc[long["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    long["ret"] = long["ret"].replace([np.inf, -np.inf], np.nan)
    for column in ("bid", "ask", "cap"):
        long[column] = np.nan
    long["exch"] = ""
    long["is_delist"] = False
    long["ticker"] = long["id"]
    long["id"] = long["id"].astype(str)
    return long[list(PANEL_COLUMNS)].sort_values(["date", "id"], ignore_index=True)


class YFinanceSource:
    """Batched downloads with retry. The whole history from ``span_start`` is downloaded on
    the first request and later requests are served from it: one request per ticker per
    year is enough for Yahoo to throttle the pull."""

    name = "yfinance"

    def __init__(self, tickers: Callable[[], Sequence[str]], span_start: date) -> None:
        self._tickers = tickers
        self._span_start = span_start
        self._span: pd.DataFrame | None = None

    def fingerprint(self) -> str:
        return f"yfinance-adjclose-v1|{RECIPE}"

    def vintage(self) -> str:
        return date.today().isoformat()

    def last_date(self) -> date:
        return date.today() - timedelta(days=1)

    def _fetch_batch(self, batch: Sequence[str], start: date, end: date) -> pd.DataFrame:
        for attempt in range(1, RETRIES + 1):
            try:
                return download_batch(batch, start, end)
            except Exception:
                if attempt == RETRIES:
                    raise
                time.sleep(BACKOFF_SECONDS * 2.0**attempt)
        raise AssertionError("unreachable")

    def _download(self, start: date, end: date) -> pd.DataFrame:
        tickers = sorted({normalise_ticker(t) for t in self._tickers()})
        padded = start - timedelta(days=PAD_DAYS)
        frames = []
        for i in range(0, len(tickers), BATCH_SIZE):
            if i:
                time.sleep(PAUSE_SECONDS)
            batch = tickers[i : i + BATCH_SIZE]
            frames.append(to_canonical(self._fetch_batch(batch, padded, end), start, end))
        return pd.concat(frames, ignore_index=True).sort_values(["date", "id"], ignore_index=True)

    def fetch_rows(self, start: date, end: date) -> pd.DataFrame:
        if self._span is None:
            self._span = self._download(self._span_start, self.last_date())
        inside = self._span["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        return self._span.loc[inside].reset_index(drop=True)


def from_config(cfg: StudyConfig) -> YFinanceSource:
    """A source whose tickers are every S&P 500 member since ``data.start``."""

    @functools.cache
    def tickers() -> list[str]:
        current, changes = fetch_sp500_changes()
        return sorted(set(build_membership(current, changes, cfg.data.start, cfg.data.end)["id"]))

    return YFinanceSource(tickers, span_start=cfg.data.start)
