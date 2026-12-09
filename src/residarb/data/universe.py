"""Point-in-time S&P 500 membership from Wikipedia, and the daily universe built on it."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterable
from datetime import date

import numpy as np
import pandas as pd

from residarb.config import UniverseConfig

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
# Wikipedia refuses requests without a descriptive user agent.
USER_AGENT = "bios611-residual-reversion/1.0 (course project; S&P 500 membership tables)"

HtmlReader = Callable[[str], list[pd.DataFrame]]


def http_text(url: str) -> str:
    import requests

    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    return response.text


def read_wikipedia(url: str) -> list[pd.DataFrame]:
    return pd.read_html(io.StringIO(http_text(url)))


def normalise_ticker(ticker: str) -> str:
    """Upper case, share classes with a dash (``BRK.B`` -> ``BRK-B``)."""
    return ticker.strip().upper().replace(".", "-").replace("/", "-")


def fetch_sp500_changes(read_html: HtmlReader = read_wikipedia) -> tuple[list[str], pd.DataFrame]:
    """Current members and the change log (``date``, ``added``, ``removed``)."""
    tables = read_html(SP500_URL)
    current = next(t for t in tables if "Symbol" in [str(c) for c in t.columns])
    logs = [
        t for t in tables + read_html(SP500_CHANGES_URL) if isinstance(t.columns, pd.MultiIndex)
    ]
    if not logs:
        raise ValueError("no S&P 500 change log found on Wikipedia; the page layout changed")
    log = logs[0].copy()
    log.columns = [" ".join(str(part) for part in col).strip() for col in log.columns]

    def column(*words: str) -> pd.Series:
        name = next(c for c in log.columns if all(w.lower() in c.lower() for w in words))
        return log[name]

    def tickers(series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).map(lambda t: normalise_ticker(t) if t else "")

    changes = pd.DataFrame(
        {
            "date": pd.to_datetime(column("date"), errors="coerce"),
            "added": tickers(column("added", "ticker")),
            "removed": tickers(column("removed", "ticker")),
        }
    ).dropna(subset=["date"])
    members = sorted({normalise_ticker(str(t)) for t in current["Symbol"].dropna()})
    return members, changes.sort_values("date", ignore_index=True)


def build_membership(
    current: Iterable[str],
    changes: pd.DataFrame,
    start: date | pd.Timestamp,
    end: date | pd.Timestamp,
) -> pd.DataFrame:
    """Membership spells ``id``, ``start``, ``end`` (end exclusive), walking the change log
    backwards from today's members."""
    first, last = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    open_until: dict[str, pd.Timestamp] = {normalise_ticker(t): last for t in current}
    spells: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    ordered = changes.sort_values("date", ascending=False)
    for day, added, removed in zip(
        ordered["date"], ordered["added"], ordered["removed"], strict=True
    ):
        if added and added in open_until:
            spells.append((added, day, open_until.pop(added)))
        if removed:
            open_until.setdefault(removed, day)
    spells.extend((ticker, first, until) for ticker, until in open_until.items())

    table = pd.DataFrame(spells, columns=["id", "start", "end"])
    table["start"] = table["start"].where(table["start"] >= first, first)
    table["end"] = table["end"].where(table["end"] <= last, last)
    table = table.loc[table["start"] < table["end"]]
    return table.sort_values(["id", "start"], ignore_index=True)


def complete_history(rows: pd.DataFrame, ids: Iterable[str], days: int) -> pd.DataFrame:
    """Dates x ids: true when the stock has a return on each of the ``days`` trading days
    ending that day."""
    wanted = rows.loc[rows["id"].isin(set(ids)), ["date", "id", "ret", "is_delist"]]
    calendar = pd.DatetimeIndex(np.sort(rows["date"].unique()), name="date")
    has_ret = wanted.pivot(index="date", columns="id", values="ret").reindex(calendar).notna()
    full = has_ret.rolling(days, min_periods=days).sum().eq(days)
    dead = wanted.loc[wanted["is_delist"]].pivot(index="date", columns="id", values="is_delist")
    dead = dead.reindex(index=calendar, columns=full.columns).eq(True)
    return full & ~dead


def _member_table(
    membership: pd.DataFrame, calendar: pd.DatetimeIndex, ids: pd.Index
) -> pd.DataFrame:
    member = np.zeros((len(calendar), len(ids)), dtype=bool)
    column = {name: k for k, name in enumerate(ids)}
    spells = membership.loc[membership["id"].isin(column)]
    first = calendar.searchsorted(spells["start"].to_numpy(), side="left")
    last = calendar.searchsorted(spells["end"].to_numpy(), side="left")
    for name, lo, hi in zip(spells["id"], first, last, strict=True):
        member[lo:hi, column[name]] = True
    return pd.DataFrame(member, index=calendar, columns=ids)


def sp500_universe_table(
    rows: pd.DataFrame, membership: pd.DataFrame, cfg: UniverseConfig
) -> pd.DataFrame:
    """Dates x ids: members that day with a complete return history and a trailing median
    dollar volume at or above the floor. Every condition looks back from the day only."""
    ids = set(membership["id"])
    history = complete_history(rows, ids, cfg.min_history_days)
    calendar = pd.DatetimeIndex(history.index)
    wanted = rows.loc[rows["id"].isin(ids), ["date", "id", "prc", "vol"]]
    volume = (
        wanted.assign(dollar=wanted["prc"] * wanted["vol"])
        .pivot(index="date", columns="id", values="dollar")
        .reindex(index=calendar, columns=history.columns)
    )
    median = volume.rolling(cfg.liquidity_window, min_periods=1).median()
    liquid = median.ge(cfg.min_median_dollar_volume)
    return history & _member_table(membership, calendar, history.columns) & liquid


def universe_to_long(table: pd.DataFrame) -> pd.DataFrame:
    dates, ids = np.nonzero(table.to_numpy(dtype=bool))
    return pd.DataFrame(
        {"date": table.index.to_numpy()[dates], "id": table.columns.to_numpy()[ids].astype(str)}
    )


def universe_from_long(long: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(long["date"], long["id"]).astype(bool)
    table.columns.name = None
    return table.sort_index().sort_index(axis=1)
