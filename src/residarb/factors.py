"""PCA factors estimated each day and one-step out-of-sample residuals.

The residual of day t+1 is ``Omega_t r_{t+1}``, where ``Omega_t = I - B_t Lambda_t'`` uses
loadings estimated through day t.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from residarb.config import FactorConfig

__all__ = [
    "CLIP",
    "DayEstimate",
    "FactorPanel",
    "estimate_day",
    "residual_panel",
    "winsorise_loadings",
]

#: Returns are clipped at +/-CLIP for estimation only; profit and loss uses them as recorded.
CLIP = 0.5


@dataclass(frozen=True)
class DayEstimate:
    lam: np.ndarray  # n x K; factor returns are lam.T @ returns
    beta: np.ndarray
    eigvals: np.ndarray
    n_winsorised: int


def winsorise_loadings(beta: np.ndarray, n_mad: float) -> tuple[np.ndarray, int]:
    """Clip each factor's loadings at median +/- n_mad MADs; return them and the count moved."""
    centre = np.median(beta, axis=0)
    mad = np.median(np.abs(beta - centre), axis=0)
    width = np.where(mad > 0, n_mad * mad, np.inf)
    clipped = np.clip(beta, centre - width, centre + width)
    return clipped, int((clipped != beta).sum())


def estimate_day(window: np.ndarray, k: int, loading_window: int, winsor_mad: float) -> DayEstimate:
    """Factor weights and loadings from a days x stocks window (no NaN) ending on day t."""
    days, n = window.shape
    if k >= min(days, n):
        raise ValueError(f"cannot take {k} factors from a {days} x {n} window")
    mean = window.mean(axis=0)
    sd = window.std(axis=0)
    if not (sd > 0).all():
        raise ValueError("a stock with constant returns cannot be standardised")
    z = (window - mean) / sd
    # The eigenvectors of z'z / days are the right singular vectors of z.
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    eigvals = singular**2 / days
    vectors = vt[:k].T
    signs = np.where(vectors.sum(axis=0) < 0, -1.0, 1.0)
    vectors = vectors * signs
    lam = vectors / np.sqrt(eigvals[:k]) / sd[:, None]

    recent = window[-loading_window:]
    factors = recent @ lam
    beta = np.linalg.lstsq(factors, recent, rcond=None)[0].T  # no intercept
    beta, moved = winsorise_loadings(beta, winsor_mad)
    return DayEstimate(lam=lam, beta=beta, eigvals=eigvals, n_winsorised=moved)


@dataclass(frozen=True)
class FactorPanel:
    """Estimates in row t use returns through day t; ``resid`` row t uses row t-1's estimates."""

    dates: pd.DatetimeIndex
    ids: pd.Index
    resid: np.ndarray  # T x N
    lam: np.ndarray  # T x N x K
    beta: np.ndarray  # T x N x K
    eigvals: np.ndarray  # T x corr_window
    n_stocks: np.ndarray
    n_winsorised: np.ndarray
    n_missing: np.ndarray  # estimation-set stocks with no return on the day

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dates=self.dates.to_numpy().astype("datetime64[D]"),
            ids=np.asarray(self.ids, dtype=str),
            resid=self.resid,
            lam=self.lam,
            beta=self.beta,
            eigvals=self.eigvals,
            n_stocks=self.n_stocks,
            n_winsorised=self.n_winsorised,
            n_missing=self.n_missing,
        )

    @classmethod
    def load(cls, path: str | Path) -> FactorPanel:
        with np.load(path) as f:
            return cls(
                dates=pd.DatetimeIndex(f["dates"], name="date"),
                ids=pd.Index(f["ids"].astype(str)),
                resid=f["resid"],
                lam=f["lam"],
                beta=f["beta"],
                eigvals=f["eigvals"],
                n_stocks=f["n_stocks"],
                n_winsorised=f["n_winsorised"],
                n_missing=f["n_missing"],
            )


def residual_panel(
    ret: pd.DataFrame, universe: pd.DataFrame, cfg: FactorConfig, clip: float = CLIP
) -> FactorPanel:
    """Each day's residual from the previous day's estimates, then that day's own estimates.

    A stock is estimated on day t when it is in the universe with a full window of returns."""
    if not (ret.index.equals(universe.index) and ret.columns.equals(universe.columns)):
        raise ValueError("ret and universe must have the same dates and ids")
    clipped = np.clip(ret.to_numpy(dtype="float64"), -clip, clip)
    member = universe.to_numpy(dtype=bool)
    n_days, n_ids = clipped.shape
    k, window_days = cfg.K, cfg.corr_window

    resid = np.full((n_days, n_ids), np.nan)
    lam = np.full((n_days, n_ids, k), np.nan)
    beta = np.full((n_days, n_ids, k), np.nan)
    eigvals = np.full((n_days, window_days), np.nan)
    n_stocks = np.zeros(n_days, dtype=np.int64)
    n_winsorised = np.zeros(n_days, dtype=np.int64)
    n_missing = np.zeros(n_days, dtype=np.int64)

    previous: tuple[np.ndarray, DayEstimate] | None = None
    for t in range(n_days):
        if previous is not None:
            cols, est = previous
            today = clipped[t, cols]
            have = np.isfinite(today)
            factor_returns = est.lam.T @ np.where(have, today, 0.0)
            resid[t, cols] = today - est.beta @ factor_returns
            n_missing[t] = int((~have).sum())

        previous = None
        if t + 1 < window_days:
            continue
        cols = np.flatnonzero(member[t])
        window = clipped[t + 1 - window_days : t + 1][:, cols]
        usable = np.isfinite(window).all(axis=0)
        usable[usable] = window[:, usable].std(axis=0) > 0
        cols, window = cols[usable], window[:, usable]
        if len(cols) <= k:
            continue
        est = estimate_day(window, k, cfg.loading_window, cfg.winsor_mad)
        lam[t, cols] = est.lam
        beta[t, cols] = est.beta
        eigvals[t, : len(est.eigvals)] = est.eigvals
        n_stocks[t] = len(cols)
        n_winsorised[t] = est.n_winsorised
        previous = (cols, est)

    return FactorPanel(
        dates=pd.DatetimeIndex(ret.index, name="date"),
        ids=pd.Index(ret.columns.astype(str)),
        resid=resid,
        lam=lam,
        beta=beta,
        eigvals=eigvals,
        n_stocks=n_stocks,
        n_winsorised=n_winsorised,
        n_missing=n_missing,
    )
