"""AR(1) fit of cumulative-residual windows (the daily-sampled Ornstein-Uhlenbeck model) and the
per-day signal panel; ``b = exp(-kappa)`` and the s-score is ``(X(L) - mu) / sigma_eq``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "Ar1Fit",
    "SignalPanel",
    "fit_ar1",
    "passes_r2",
    "passes_speed",
    "paths_from_increments",
    "signal_panel",
]


@dataclass(frozen=True)
class Ar1Fit:
    b: np.ndarray
    a: np.ndarray
    r2: np.ndarray
    kappa: np.ndarray
    half_life: np.ndarray  # days
    mu: np.ndarray
    sigma_eq: np.ndarray
    s: np.ndarray


def paths_from_increments(increments: np.ndarray) -> np.ndarray:
    """Running sums along the last axis, with a starting zero prepended."""
    zero = np.zeros(increments.shape[:-1] + (1,))
    return np.concatenate([zero, np.cumsum(increments, axis=-1)], axis=-1)


def fit_ar1(paths: np.ndarray) -> Ar1Fit:
    """Regress each path (last axis) on its own lag."""
    x, y = paths[..., :-1], paths[..., 1:]
    n = x.shape[-1]
    mx, my = x.mean(axis=-1, keepdims=True), y.mean(axis=-1, keepdims=True)
    sxx = ((x - mx) ** 2).sum(axis=-1)
    sxy = ((x - mx) * (y - my)).sum(axis=-1)
    syy = ((y - my) ** 2).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = sxy / sxx
        a = my[..., 0] - b * mx[..., 0]
        sse = np.maximum(syy - b * sxy, 0.0)
        r2 = 1.0 - sse / syy
        variance = sse / (n - 2)
        kappa = np.where(b > 0, -np.log(np.where(b > 0, b, 1.0)), np.nan)
        mean_reverting = (b > 0) & (b < 1)
        half_life = np.where(
            mean_reverting, np.log(2.0) / np.where(mean_reverting, kappa, 1.0), np.nan
        )
        stationary = np.abs(b) < 1
        mu = np.where(stationary, a / np.where(stationary, 1.0 - b, 1.0), np.nan)
        sigma_eq = np.where(
            stationary, np.sqrt(variance / np.where(stationary, 1.0 - b**2, 1.0)), np.nan
        )
        s = (paths[..., -1] - mu) / sigma_eq
    return Ar1Fit(b=b, a=a, r2=r2, kappa=kappa, half_life=half_life, mu=mu, sigma_eq=sigma_eq, s=s)


def passes_speed(fit: Ar1Fit, n_transitions: int, max_reversion_time_frac: float) -> np.ndarray:
    """0 < b < 1 and a reversion time 1/kappa of at most that fraction of the window."""
    with np.errstate(invalid="ignore", divide="ignore"):
        slow_limit = max_reversion_time_frac * n_transitions
        ok = (fit.b > 0) & (fit.b < 1) & (1.0 / fit.kappa <= slow_limit)
    return np.asarray(ok)


def passes_r2(fit: Ar1Fit, min_r2: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.asarray(fit.r2 > min_r2)


@dataclass(frozen=True)
class SignalPanel:
    """Dates x ids fits of each stock's window ending that day; NaN where not ``valid``."""

    dates: pd.DatetimeIndex
    ids: pd.Index
    valid: np.ndarray
    x_last: np.ndarray
    sd_eps: np.ndarray
    b: np.ndarray
    r2: np.ndarray
    kappa: np.ndarray
    half_life: np.ndarray
    mu: np.ndarray
    sigma_eq: np.ndarray
    s: np.ndarray

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        arrays["dates"] = self.dates.to_numpy().astype("datetime64[D]")
        arrays["ids"] = np.asarray(self.ids, dtype=str)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> SignalPanel:
        with np.load(path) as f:
            arrays = {name: f[name] for name in f.files}
        arrays["dates"] = pd.DatetimeIndex(arrays["dates"], name="date")
        arrays["ids"] = pd.Index(arrays["ids"].astype(str))
        return cls(**arrays)


def signal_panel(
    resid: np.ndarray,
    universe: np.ndarray,
    dates: pd.DatetimeIndex,
    ids: pd.Index,
    window: int,
    chunk: int = 256,
) -> SignalPanel:
    """Fit every stock's window on every day; row t uses the residuals of days t-L+1..t."""
    n_days, n_ids = resid.shape
    out = {
        name: np.full((n_days, n_ids), np.nan)
        for name in ("x_last", "sd_eps", "b", "r2", "kappa", "half_life", "mu", "sigma_eq", "s")
    }
    valid = np.zeros((n_days, n_ids), dtype=bool)
    if n_days >= window:
        # windows[j] holds the residuals of days j .. j+window-1 and belongs to day j+window-1
        windows = np.lib.stride_tricks.sliding_window_view(resid, window, axis=0)
        for start in range(0, windows.shape[0], chunk):
            block = windows[start : start + chunk]
            rows = slice(start + window - 1, start + window - 1 + block.shape[0])
            complete = np.isfinite(block).all(axis=-1) & universe[rows]
            fit = fit_ar1(paths_from_increments(np.where(complete[..., None], block, np.nan)))
            valid[rows] = complete
            out["x_last"][rows] = np.where(complete, block.sum(axis=-1), np.nan)
            out["sd_eps"][rows] = np.where(complete, block.std(axis=-1, ddof=1), np.nan)
            for name in ("b", "r2", "kappa", "half_life", "mu", "sigma_eq", "s"):
                out[name][rows] = getattr(fit, name)
    return SignalPanel(dates=dates, ids=ids, valid=valid, **out)
