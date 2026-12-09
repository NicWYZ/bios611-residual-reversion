"""The reversal and threshold rules, their stock-level books and costs.

The book is ``W_t = Omega_t' u_t / ||Omega_t' u_t||_1``. The book decided at the close of day t
earns day t+1's returns as recorded (not clipped).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from residarb.config import StudyConfig
from residarb.factors import CLIP

if TYPE_CHECKING:
    from residarb.pipeline import Study

__all__ = [
    "Book",
    "build_books",
    "delayed_gross_returns",
    "net_returns",
    "reversal_positions",
    "stock_book",
    "threshold_positions",
]


@dataclass(frozen=True)
class Book:
    """Row t of weights, turnover, short and counts is decided at the close of day t;
    row t of the returns is earned on day t by the book of day t-1."""

    weights: np.ndarray  # T x N
    n_long: np.ndarray
    n_short: np.ndarray
    turnover: np.ndarray
    short: np.ndarray
    gross_ret: np.ndarray
    big_move_ret: np.ndarray  # part of gross_ret from returns beyond CLIP
    n_missing_held: np.ndarray


def reversal_positions(
    x_last: np.ndarray, sd_eps: np.ndarray, valid: np.ndarray, window: int
) -> np.ndarray:
    """u = -(z - mean(z)) with z = X(L) / (sd_eps * sqrt(L)); zero where not valid."""
    u = np.zeros(len(x_last))
    ok = valid & (sd_eps > 0)
    if ok.any():
        z = x_last[ok] / (sd_eps[ok] * np.sqrt(window))
        u[ok] = -(z - z.mean())
    return u


def threshold_positions(
    s: np.ndarray, r2: np.ndarray, valid: np.ndarray, threshold: float, min_r2: float
) -> np.ndarray:
    """-1 above the threshold, +1 below minus it, where R-squared exceeds min_r2; else 0."""
    with np.errstate(invalid="ignore"):
        tradeable = valid & np.isfinite(s) & (r2 > min_r2)
        u = np.where(tradeable & (s > threshold), -1.0, 0.0)
        u = np.where(tradeable & (s < -threshold), 1.0, u)
    return u


def stock_book(u: np.ndarray, lam: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Residual positions to stock weights with unit gross exposure."""
    raw = u - lam @ (beta.T @ u)
    gross = np.abs(raw).sum()
    return raw / gross if gross > 0 else np.zeros_like(raw)


def _run(positions: np.ndarray, study: Study) -> Book:
    n_days, n_ids = positions.shape
    lam, beta, ret = study.factors.lam, study.factors.beta, study.ret
    weights = np.zeros((n_days, n_ids))
    for t in range(n_days):
        estimated = np.isfinite(lam[t, :, 0])
        u = np.where(estimated, positions[t], 0.0)
        if not u.any():
            continue
        weights[t, estimated] = stock_book(u[estimated], lam[t, estimated], beta[t, estimated])

    previous = np.vstack([np.zeros((1, n_ids)), weights[:-1]])
    held = previous != 0
    earned = np.where(np.isfinite(ret), ret, 0.0) * previous
    big = held & np.isfinite(ret) & (np.abs(ret) > CLIP)
    return Book(
        weights=weights,
        n_long=(positions > 0).sum(axis=1),
        n_short=(positions < 0).sum(axis=1),
        turnover=np.abs(weights - previous).sum(axis=1),
        short=np.maximum(-weights, 0.0).sum(axis=1),
        gross_ret=earned.sum(axis=1),
        big_move_ret=np.where(big, earned, 0.0).sum(axis=1),
        n_missing_held=(held & ~np.isfinite(ret)).sum(axis=1),
    )


def build_books(study: Study, cfg: StudyConfig) -> dict[str, Book]:
    sig = study.signals
    n_days, n_ids = sig.valid.shape
    reversal = np.zeros((n_days, n_ids))
    threshold = np.zeros((n_days, n_ids))
    for t in range(n_days):
        if not sig.valid[t].any():
            continue
        reversal[t] = reversal_positions(sig.x_last[t], sig.sd_eps[t], sig.valid[t], cfg.signal.L)
        threshold[t] = threshold_positions(
            sig.s[t], sig.r2[t], sig.valid[t], cfg.ou.gpz_threshold, cfg.ou.gpz_min_r2
        )
    return {"reversal": _run(reversal, study), "threshold": _run(threshold, study)}


def delayed_gross_returns(weights: np.ndarray, ret: np.ndarray, delay: int) -> np.ndarray:
    """Gross returns when the book of day t earns day t+1+delay; ``delay=0`` gives ``gross_ret``."""
    if delay < 0:
        raise ValueError("delay must be non-negative")
    ret = np.where(np.isfinite(ret), ret, 0.0)
    lag = 1 + delay
    out = np.zeros(len(ret))
    if lag < len(ret):
        out[lag:] = (weights[:-lag] * ret[lag:]).sum(axis=1)
    return out


def net_returns(book: Book, per_side_bps: float, borrow_annual: float) -> np.ndarray:
    """Returns after costs; the cost of the book decided on day t is taken from day t+1."""
    cost = per_side_bps / 1e4 * book.turnover + borrow_annual / 252.0 * book.short
    return book.gross_ret - np.concatenate([[0.0], cost[:-1]])
