"""Null references for the 30-day AR(1) fit: random walks, Ornstein-Uhlenbeck paths with a known
half-life and shuffled windows, plus the indirect half-life estimate. Generators return increments.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from residarb.ou import Ar1Fit, passes_r2, passes_speed

__all__ = [
    "indirect_half_life",
    "isotonic_increasing",
    "ou_increments",
    "random_walk_increments",
    "shuffle_within_windows",
    "summarise",
]


def random_walk_increments(n_paths: int, window: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((n_paths, window))


def ou_increments(
    n_paths: int, window: int, half_life_days: float, rng: np.random.Generator
) -> np.ndarray:
    """Increments of ``X(k+1) = b X(k) + e``, unit-variance e, started from its stationary law."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    b = 2.0 ** (-1.0 / half_life_days)
    level = np.empty((n_paths, window + 1))
    level[:, 0] = rng.standard_normal(n_paths) / np.sqrt(1.0 - b**2)
    shocks = rng.standard_normal((n_paths, window))
    for k in range(window):
        level[:, k + 1] = b * level[:, k] + shocks[:, k]
    return np.diff(level, axis=1)


def shuffle_within_windows(windows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each row's values in an independent random order."""
    windows = np.asarray(windows)
    order = np.argsort(rng.random(windows.shape), axis=-1)
    return np.take_along_axis(windows, order, axis=-1)


def summarise(fit: Ar1Fit, window: int, ou_cfg: Any) -> dict[str, float]:
    """Shares and medians over fits with a finite slope; half-life quartiles over 0 < b < 1."""
    b = np.asarray(fit.b).ravel()
    finite = np.isfinite(b)
    b = b[finite]
    half_life = np.asarray(fit.half_life).ravel()[finite]
    speed = passes_speed(fit, window, ou_cfg.max_reversion_time_frac).ravel()[finite]
    r2 = passes_r2(fit, ou_cfg.gpz_min_r2).ravel()[finite]
    between = (b > 0) & (b < 1)
    n = int(b.size)
    if n == 0:
        nan = float("nan")
        return {
            "n": 0,
            "share_b_between_0_and_1": nan,
            "share_b_at_least_1": nan,
            "pass_speed": nan,
            "pass_r2": nan,
            "median_b": nan,
            "half_life_q25": nan,
            "half_life_median": nan,
            "half_life_q75": nan,
            "half_life_median_passing": nan,
        }
    hl = half_life[between]
    q25, q50, q75 = np.quantile(hl, [0.25, 0.5, 0.75]) if hl.size else (np.nan,) * 3
    return {
        "n": n,
        "share_b_between_0_and_1": float(between.mean()),
        "share_b_at_least_1": float((b >= 1).mean()),
        "pass_speed": float(speed.mean()),
        "pass_r2": float(r2.mean()),
        "median_b": float(np.median(b)),
        "half_life_q25": float(q25),
        "half_life_median": float(q50),
        "half_life_q75": float(q75),
        "half_life_median_passing": float(np.median(half_life[speed])) if speed.any() else float("nan"),
    }


def isotonic_increasing(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Least-squares non-decreasing fit to ``values`` (pool-adjacent-violators)."""
    y = np.asarray(values, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    levels: list[float] = []
    wsum: list[float] = []
    sizes: list[int] = []
    for yi, wi in zip(y, w, strict=True):
        levels.append(float(yi))
        wsum.append(float(wi))
        sizes.append(1)
        while len(levels) > 1 and levels[-2] > levels[-1]:
            w_new = wsum[-2] + wsum[-1]
            lev = (levels[-2] * wsum[-2] + levels[-1] * wsum[-1]) / w_new
            size = sizes[-2] + sizes[-1]
            del levels[-1], wsum[-1], sizes[-1]
            levels[-1], wsum[-1], sizes[-1] = lev, w_new, size
    return np.repeat(levels, sizes)


def indirect_half_life(
    grid_half_lives: np.ndarray,
    grid_median_b: np.ndarray,
    random_walk_median_b: float,
    target_median_b: float,
) -> float | str:
    """The OU half-life (days) whose simulated median slope equals the target, interpolating
    log half-life in the isotonic grid; a string when the target is outside the grid."""
    h = np.asarray(grid_half_lives, dtype=float)
    if h.size < 2 or np.any(np.diff(h) <= 0):
        raise ValueError("grid_half_lives must be increasing with at least two points")
    fitted = isotonic_increasing(np.asarray(grid_median_b, dtype=float))
    levels = np.unique(fitted)
    log_h = np.log(h)
    reps = np.array([log_h[fitted == lev].mean() for lev in levels])
    lo, hi = levels[0], levels[-1]
    if target_median_b < lo:
        return f"shorter than {h[0]:g} days"
    if target_median_b > hi:
        if target_median_b <= random_walk_median_b:
            return f"longer than {h[-1]:g} days"
        return "above the random walk"
    if levels.size == 1:
        return float(np.exp(reps[0]))
    return float(np.exp(np.interp(target_median_b, levels, reps)))
