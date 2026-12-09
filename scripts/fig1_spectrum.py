"""Figure 1: the eigenvalue spectrum of the daily correlation matrix against the
Marchenko-Pastur noise edge, and the variance share of the first K components over time.

Reads data/derived; writes figures/fig1_spectrum.png and results/fig1.json.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from residarb import factors, figstyle
from residarb.config import load_config
from residarb.pipeline import load_study

LATER_DAY_GREY = "#444444"
NONZERO_TOL = 1e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    return parser.parse_args()


def mp_edge(n_stocks: np.ndarray, window: int) -> np.ndarray:
    q = np.asarray(n_stocks, dtype=float) / window
    return (1.0 + np.sqrt(q)) ** 2


def rescaled_edge(n_stocks: np.ndarray, ev1: np.ndarray, window: int) -> np.ndarray:
    """Marchenko-Pastur edge with the first eigenvalue removed."""
    n = np.asarray(n_stocks, dtype=float)
    return (1.0 - np.asarray(ev1, dtype=float) / n) * (1.0 + np.sqrt((n - 1.0) / window)) ** 2


def day_summary(
    prefix: str, date: pd.Timestamp, ev: np.ndarray, n: float, window: int, k_fac: int
) -> dict:
    edge = float(mp_edge(np.array([n]), window)[0])
    out: dict = {
        f"{prefix}_date": date.date().isoformat(),
        f"{prefix}_n_stocks": int(n),
        f"{prefix}_q": n / window,
        f"{prefix}_edge": edge,
        f"{prefix}_n_nonzero": int((ev > NONZERO_TOL).sum()),
        f"{prefix}_ratio_ev{k_fac}_ev{k_fac + 1}": float(ev[k_fac - 1] / ev[k_fac]),
        f"{prefix}_n_above_edge": int((ev > edge).sum()),
        f"{prefix}_share_pc1": float(ev[0] / n),
        f"{prefix}_share_top{k_fac}": float(ev[:k_fac].sum() / n),
    }
    for k in range(k_fac + 1):
        out[f"{prefix}_ev{k + 1}"] = float(ev[k])
    return out


def main() -> None:
    args = parse_args()
    figstyle.apply()
    cfg = load_config(args.config)
    start = pd.Timestamp(cfg.walkforward.first_test_date)
    window = int(cfg.factors.corr_window)
    K = int(cfg.factors.K)

    study = load_study("data/derived", signals=False, books=False)
    dates = study.dates
    eig = np.asarray(study.factors.eigvals, dtype=float)
    n_all = np.asarray(study.factors.n_stocks, dtype=float)

    keep = (dates >= start) & np.isfinite(eig[:, 0]) & (n_all > 0)
    d = dates[keep]
    ev = eig[keep]
    n = n_all[keep]
    if len(d) == 0:
        raise SystemExit("no days with eigenvalues in the report period")
    trace_err = float(np.nanmax(np.abs(np.nansum(ev, axis=1) - n)))

    edge = mp_edge(n, window)
    evz = np.where(np.isfinite(ev), ev, 0.0)
    above = evz > edge[:, None]
    n_above = above.sum(axis=1)
    share1 = evz[:, 0] / n
    share5 = evz[:, :K].sum(axis=1) / n
    share_above_var = np.where(above, evz, 0.0).sum(axis=1) / n
    edge_r = rescaled_edge(n, evz[:, 0], window)
    n_above_r = (evz > edge_r[:, None]).sum(axis=1)

    res: dict = {
        "report_start": d[0].date().isoformat(),
        "report_end": d[-1].date().isoformat(),
        "n_days": int(len(d)),
        "n_days_report_period_total": int((dates >= start).sum()),
        "frequency": "daily",
        "window_days": window,
        "n_factors": K,
        "return_clip": float(factors.CLIP),
        "universe_rule": (
            f"S&P 500 members that day with a return on each of the "
            f"{cfg.universe.min_history_days} trading days ending that day (that day not "
            f"their delisting row) and a median daily dollar volume (price times shares) "
            f"over the {cfg.universe.liquidity_window} trading days ending that day of at "
            f"least {cfg.universe.min_median_dollar_volume:,.0f} dollars; the PCA also "
            f"drops a stock whose clipped returns have zero variance over the "
            f"{window}-day window"
        ),
        "max_abs_trace_error": trace_err,
    }
    res |= day_summary("first", d[0], evz[0], n[0], window, K)
    res |= day_summary("last", d[-1], evz[-1], n[-1], window, K)
    for name, x in (("share_pc1", share1), (f"share_top{K}", share5)):
        res[f"{name}_mean"] = float(x.mean())
        res[f"{name}_min"] = float(x.min())
        res[f"{name}_min_date"] = d[int(np.argmin(x))].date().isoformat()
        res[f"{name}_max"] = float(x.max())
        res[f"{name}_max_date"] = d[int(np.argmax(x))].date().isoformat()
    res["n_above_edge_median"] = float(np.median(n_above))
    res["n_above_edge_min"] = int(n_above.min())
    res["n_above_edge_min_date"] = d[int(np.argmin(n_above))].date().isoformat()
    res["n_above_edge_max"] = int(n_above.max())
    res["n_above_edge_max_date"] = d[int(np.argmax(n_above))].date().isoformat()
    res[f"frac_days_ev{K}_above_edge"] = float((evz[:, K - 1] > edge).mean())
    res[f"frac_days_ev{K + 1}_above_edge"] = float((evz[:, K] > edge).mean())
    res["mean_variance_share_above_edge"] = float(share_above_var.mean())
    res["first_rescaled_edge"] = float(edge_r[0])
    res["last_rescaled_edge"] = float(edge_r[-1])
    res["count_above_rescaled_edge_median"] = float(np.median(n_above_r))
    res["count_above_rescaled_edge_min"] = int(n_above_r.min())
    res["count_above_rescaled_edge_max"] = int(n_above_r.max())
    res["share_days_fifth_above_rescaled_edge"] = float((evz[:, K - 1] > edge_r).mean())
    res["n_stocks_min"] = int(n.min())
    res["n_stocks_max"] = int(n.max())
    figstyle.write_results("fig1", res)

    fig = plt.figure(figsize=(10.5, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], hspace=0.32, wspace=0.28)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b)

    ax_a.axvspan(0.75, K + 0.5, color=figstyle.GRID, alpha=0.7, lw=0, zorder=0)
    ax_a.text(
        np.sqrt(0.75 * (K + 0.5)),
        0.98,
        f"first {K}\nranks",
        transform=ax_a.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8,
        color=figstyle.TEXT_SECONDARY,
    )
    day_style = ((0, figstyle.MUTED, "top"), (-1, LATER_DAY_GREY, "bottom"))
    for i, colour, _ in day_style:
        e = evz[i]
        e = e[e > NONZERO_TOL]
        r = np.arange(1, len(e) + 1)
        ax_a.plot(r, e, color=colour, lw=1.6, label=f"{d[i]:%Y-%m-%d} (N = {int(n[i])})")
        ax_a.plot(r[:K], e[:K], "o", color=colour, ms=5, mec="white", mew=0.8)
    for i, colour, va in day_style:
        ax_a.axhline(edge[i], color=colour, lw=1.0, ls="--")
        ax_a.text(
            290,
            edge[i] * (1.05 if va == "bottom" else 1 / 1.05),
            f"edge {d[i]:%Y-%m-%d}: {edge[i]:.2f}",
            ha="right",
            va=va,
            fontsize=8,
            color=figstyle.TEXT_SECONDARY,
        )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.75, 300)
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.set_xlabel("rank (log scale)")
    ax_a.set_ylabel("eigenvalue of the correlation matrix (log scale)")
    ax_a.set_title("(a) Spectrum on two days")
    ax_a.legend(loc="lower left")

    ax_b.plot(d, 100 * share5, color=figstyle.SERIES[0], lw=1.0, label=f"first {K} components")
    ax_b.plot(d, 100 * share1, color=figstyle.SERIES[1], lw=1.0, label="first component")
    ax_b.set_ylim(0, 100 * max(share5.max(), share1.max()) * 1.25)
    ax_b.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax_b.set_ylabel("share of total variance")
    ax_b.set_title(f"(b) Variance explained, {window}-day window")
    ax_b.legend(loc="upper left", ncol=2)
    ax_b.tick_params(labelbottom=False)

    ax_c.plot(d, n_above, color=figstyle.SERIES[2], lw=1.0, drawstyle="steps-post")
    ax_c.axhline(K, color=figstyle.TEXT_SECONDARY, lw=1.0, ls="--")
    ax_c.text(
        d[-1],
        K - 0.3,
        f"{K} factors in the model",
        ha="right",
        va="top",
        fontsize=8,
        color=figstyle.TEXT_SECONDARY,
    )
    ax_c.set_ylim(0, n_above.max() + 2)
    ax_c.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_c.set_ylabel("eigenvalues above the edge")
    ax_c.set_xlabel(f"trading day, daily (end of the {window}-day window)")
    ax_c.set_title("(c) Count above that day's noise edge")
    ax_c.set_xlim(d[0], d[-1])

    figstyle.save(fig, "figures/fig1_spectrum.png")


if __name__ == "__main__":
    main()
