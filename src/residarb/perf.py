"""Performance statistics of daily returns of a book with one dollar of gross exposure,
so the cumulative return is a running sum.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from residarb.book import Book

__all__ = [
    "TRADING_DAYS",
    "bootstrap_ci",
    "breakeven_bps",
    "charged",
    "max_drawdown",
    "sharpe",
    "stationary_bootstrap_indices",
    "yearly_table",
]

TRADING_DAYS = 252


def sharpe(x: np.ndarray) -> float:
    """Annualised Sharpe ratio of daily returns, ignoring NaN entries."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    if not sd > 0:
        return float("nan")
    return float(np.sqrt(TRADING_DAYS) * x.mean() / sd)


def stationary_bootstrap_indices(
    n: int, mean_block: float, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Index arrays of the Politis-Romano stationary bootstrap, shape (n_boot, n)."""
    if n < 1 or n_boot < 1:
        raise ValueError("n and n_boot must be positive")
    if mean_block < 1:
        raise ValueError("mean_block must be at least 1")
    p = 1.0 / mean_block
    starts = rng.integers(0, n, size=(n_boot, n))
    new_block = rng.random((n_boot, n)) < p
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for i in range(1, n):
        idx[:, i] = np.where(new_block[:, i], starts[:, i], (idx[:, i - 1] + 1) % n)
    return idx


def bootstrap_ci(
    x: np.ndarray,
    stat: Callable[[np.ndarray], float],
    mean_block: float = 21,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    return_n_dropped: bool = False,
) -> tuple[float, float] | tuple[float, float, int]:
    """Percentile interval of ``stat`` over stationary-bootstrap resamples of the rows of
    ``x``; resamples with a non-finite statistic are dropped."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(x), mean_block, n_boot, rng)
    draws = np.array([stat(x[row]) for row in idx], dtype=float)
    finite = np.isfinite(draws)
    n_dropped = int((~finite).sum())
    alpha = (1.0 - level) / 2.0
    if finite.any():
        lo, hi = np.quantile(draws[finite], [alpha, 1.0 - alpha])
    else:
        lo, hi = float("nan"), float("nan")
    if return_n_dropped:
        return float(lo), float(hi), n_dropped
    return float(lo), float(hi)


def charged(daily: np.ndarray) -> np.ndarray:
    """A quantity decided on day t (turnover, short notional) moved to day t+1, when charged."""
    daily = np.asarray(daily, dtype=float)
    return np.concatenate([[0.0], daily[:-1]])


def breakeven_bps(book: Book, mask: np.ndarray, borrow_annual: float) -> float:
    """The per-side cost in basis points at which the mean net return over ``mask`` is zero."""
    mask = np.asarray(mask, dtype=bool)
    turn = charged(book.turnover)
    borrow = borrow_annual / 252.0 * charged(book.short)
    mean_turn = turn[mask].mean()
    if not mean_turn > 0:
        return float("nan")
    gross = np.asarray(book.gross_ret, dtype=float)[mask].mean()
    return float((gross - borrow[mask].mean()) / mean_turn * 1e4)


def max_drawdown(x: np.ndarray) -> float:
    """Largest fall of the cumulative return from its running peak, starting from zero."""
    x = np.asarray(x, dtype=float)
    cum = np.concatenate([[0.0], np.nancumsum(x)])
    return float((np.maximum.accumulate(cum) - cum).max())


def yearly_table(dates: pd.DatetimeIndex, series: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per calendar year: days, and each series' annualised Sharpe ratio and mean."""
    dates = pd.DatetimeIndex(dates)
    frame = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in series.items()}, index=dates)
    rows = {}
    for year, group in frame.groupby(frame.index.year):
        row: dict[str, float] = {"days": float(len(group))}
        for name in series:
            row[f"{name}_sharpe"] = sharpe(group[name].to_numpy())
            row[f"{name}_mean"] = float(np.nanmean(group[name].to_numpy()) * TRADING_DAYS)
        rows[int(year)] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "year"
    return table
