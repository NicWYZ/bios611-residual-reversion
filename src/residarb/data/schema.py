"""The long price panel: one row per stock per day."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FLOAT_COLUMNS = ("ret", "prc", "bid", "ask", "cap", "vol")
STRING_COLUMNS = ("id", "exch", "ticker")
PANEL_COLUMNS = (
    "date", "id", "ret", "prc", "bid", "ask", "cap", "vol", "exch", "is_delist", "ticker",
)
# A daily return above this (20,000%) is a data error.
MAX_DAILY_RETURN = 200.0


@dataclass(frozen=True)
class Panel:
    rows: pd.DataFrame


def empty_rows() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="float64") for c in PANEL_COLUMNS})
    frame["date"] = pd.to_datetime(frame["date"])
    for column in STRING_COLUMNS:
        frame[column] = frame[column].astype(object)
    frame["is_delist"] = frame["is_delist"].astype(bool)
    return frame


def validate_panel(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` on wrong columns or types, duplicate rows, or impossible values."""
    if set(df.columns) != set(PANEL_COLUMNS):
        raise ValueError(f"panel: columns {list(df.columns)}, expected {list(PANEL_COLUMNS)}")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]) or df["date"].isna().any():
        raise ValueError("panel: 'date' must be datetime64 without missing values")
    for column in FLOAT_COLUMNS:
        if df[column].dtype != np.float64:
            raise ValueError(f"panel: '{column}' must be float64, got {df[column].dtype}")
    if df["id"].isna().any() or df["is_delist"].dtype != bool:
        raise ValueError("panel: missing 'id' or non-bool 'is_delist'")
    if df.duplicated(["date", "id"]).any():
        raise ValueError("panel: duplicate (date, id) rows")
    if (df["prc"] <= 0).any() or (df["vol"] < 0).any():
        raise ValueError("panel: non-positive price or negative volume")
    ret = df["ret"].dropna()
    if np.isinf(ret).any() or (ret < -1.0).any() or (ret > MAX_DAILY_RETURN).any():
        raise ValueError("panel: return out of bounds")
