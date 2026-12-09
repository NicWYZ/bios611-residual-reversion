"""Trading calendar and wide tables from the long price panel."""

from __future__ import annotations

import pandas as pd


def to_wide(rows: pd.DataFrame, field: str) -> pd.DataFrame:
    wide = rows.pivot(index="date", columns="id", values=field)
    return wide.sort_index().sort_index(axis=1)


def trading_calendar(rows: pd.DataFrame, min_share: float = 0.5) -> pd.DatetimeIndex:
    """Dates on which at least ``min_share`` of the trailing 21-day median count of stocks
    have a price; drops holidays with a few stray rows and reads no later date."""
    priced = rows.loc[rows["prc"].notna() & ~rows["is_delist"]]
    counts = priced.groupby("date")["id"].nunique().sort_index()
    usual = counts.rolling(21, min_periods=1).median()
    return pd.DatetimeIndex(counts.index[counts >= min_share * usual], name="date")


def align_to_calendar(rows: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    kept = rows.loc[rows["date"].isin(calendar)]
    return kept.sort_values(["date", "id"], ignore_index=True)
