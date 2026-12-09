"""Figure 3: the estimated half-life of the 30-day cumulative residuals, against simulated
random walks, Ornstein-Uhlenbeck paths of known half-life and the residuals shuffled within
their window, and the share of each that passes the filters.

Reads data/derived; writes figures/fig3_halflife.png and results/fig3.json.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from residarb import figstyle
from residarb.config import load_config
from residarb.nulls import (
    indirect_half_life,
    ou_increments,
    random_walk_increments,
    shuffle_within_windows,
    summarise,
)
from residarb.ou import Ar1Fit, fit_ar1, passes_speed, paths_from_increments
from residarb.pipeline import load_study

SEED = 611
SHUFFLE_SAMPLE = 300_000
OU_HALF_LIVES = (5, 10, 15)
GRID_HALF_LIVES = (5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300)
HL_XLIM = 20.0
HL_BINS = np.arange(0.0, HL_XLIM + 1e-9, 0.5)
B_RANGE = (0.4, 1.1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    return parser.parse_args()


def stored_fit(signals, mask: np.ndarray) -> Ar1Fit:
    nan = np.full(int(mask.sum()), np.nan)
    return Ar1Fit(
        b=signals.b[mask],
        a=nan,
        r2=signals.r2[mask],
        kappa=signals.kappa[mask],
        half_life=signals.half_life[mask],
        mu=nan,
        sigma_eq=nan,
        s=nan,
    )


def ecdf_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Largest vertical distance between the empirical distribution functions."""
    x, y = np.sort(x[np.isfinite(x)]), np.sort(y[np.isfinite(y)])
    points = np.concatenate([x, y])
    fx = np.searchsorted(x, points, side="right") / x.size
    fy = np.searchsorted(y, points, side="right") / y.size
    return float(np.max(np.abs(fx - fy)))


def hl_density(fit: Ar1Fit) -> np.ndarray:
    """Half-life density over HL_BINS, normalised by all fits with 0 < b < 1."""
    hl = np.asarray(fit.half_life).ravel()
    hl = hl[np.isfinite(hl)]
    counts, _ = np.histogram(hl, bins=HL_BINS)
    return counts / (hl.size * np.diff(HL_BINS))


def main() -> None:
    a = parse_args()
    cfg = load_config(a.config)
    figstyle.apply()
    L = cfg.signal.L
    n_sim = cfg.ou.null_sim_paths
    rng = np.random.default_rng(SEED)

    study = load_study("data/derived", signals=True, books=False)
    sg = study.signals
    start = pd.Timestamp(cfg.walkforward.first_test_date)
    in_report = np.asarray(study.dates >= start)
    mask = sg.valid & in_report[:, None]
    t_idx, i_idx = np.nonzero(mask)

    fits: dict[str, Ar1Fit] = {"data": stored_fit(sg, mask)}

    pick = np.sort(rng.choice(t_idx.size, size=min(SHUFFLE_SAMPLE, t_idx.size), replace=False))
    rows = t_idx[pick][:, None] + np.arange(-L + 1, 1)[None, :]
    windows = study.factors.resid[rows, i_idx[pick][:, None]]
    if not np.isfinite(windows).all():
        raise RuntimeError("a valid window has a missing residual")
    refit = fit_ar1(paths_from_increments(windows))
    rebuild_err = float(np.nanmax(np.abs(refit.b - sg.b[t_idx[pick], i_idx[pick]])))
    fits["shuffled"] = fit_ar1(paths_from_increments(shuffle_within_windows(windows, rng)))

    fits["rw"] = fit_ar1(paths_from_increments(random_walk_increments(n_sim, L, rng)))
    for h in OU_HALF_LIVES:
        fits[f"ou{h}"] = fit_ar1(paths_from_increments(ou_increments(n_sim, L, h, rng)))

    results: dict = {
        "report_start": start.date().isoformat(),
        "report_end": study.dates[-1].date().isoformat(),
        "window_l": L,
        "n_data_windows": int(t_idx.size),
        "n_shuffled_windows": int(pick.size),
        "n_sim_paths": n_sim,
        "seed": SEED,
        "max_half_life_passing_filter": cfg.ou.max_reversion_time_frac * L * np.log(2.0),
        "shuffle_rebuild_max_abs_b_error": rebuild_err,
    }
    summaries = {}
    for name, fit in fits.items():
        summaries[name] = summarise(fit, L, cfg.ou)
        for key, value in summaries[name].items():
            results[f"{name}_{key}"] = value

    b_data = fits["data"].b
    results["ks_distance_b_data_vs_rw"] = ecdf_distance(b_data, fits["rw"].b)
    results["ks_distance_b_data_vs_shuffled"] = ecdf_distance(b_data, fits["shuffled"].b)
    results["ks_distance_b_shuffled_vs_rw"] = ecdf_distance(fits["shuffled"].b, fits["rw"].b)
    results["ks_note"] = "no p-value: data windows overlap and are not independent"

    rw_b = summaries["rw"]["median_b"]
    years = np.asarray(study.dates[t_idx].year)
    sub_years = years[pick]
    b_sub = sg.b[t_idx[pick], i_idx[pick]]
    data_pass = passes_speed(fits["data"], L, cfg.ou.max_reversion_time_frac)
    data_year_b, shuf_year_b = [], []
    for year in np.unique(years):
        sel = sub_years == year
        data_year_b.append(float(np.median(b_sub[sel])))
        shuf_year_b.append(float(np.median(fits["shuffled"].b[sel])))
        results[f"data_median_b_{year}"] = data_year_b[-1]
        results[f"shuffled_median_b_{year}"] = shuf_year_b[-1]
        results[f"n_shuffled_windows_{year}"] = int(sel.sum())
        all_sel = years == year
        results[f"data_all_windows_median_b_{year}"] = float(np.median(b_data[all_sel]))
        results[f"data_all_windows_pass_speed_{year}"] = float(data_pass[all_sel].mean())
    data_year_b, shuf_year_b = np.array(data_year_b), np.array(shuf_year_b)
    results["n_years"] = int(data_year_b.size)
    results["data_median_b_year_min"] = float(data_year_b.min())
    results["data_median_b_year_max"] = float(data_year_b.max())
    results["shuffled_median_b_year_min"] = float(shuf_year_b.min())
    results["shuffled_median_b_year_max"] = float(shuf_year_b.max())
    results["n_years_data_median_below_random_walk"] = int((data_year_b < rw_b).sum())
    results["n_years_shuffled_median_below_random_walk"] = int((shuf_year_b < rw_b).sum())
    results["n_years_data_median_below_shuffled"] = int((data_year_b < shuf_year_b).sum())
    all_year_b = np.array([results[f"data_all_windows_median_b_{y}"] for y in np.unique(years)])
    results["data_all_windows_median_b_year_min"] = float(all_year_b.min())
    results["data_all_windows_median_b_year_max"] = float(all_year_b.max())
    results["n_years_data_all_windows_median_below_random_walk"] = int((all_year_b < rw_b).sum())

    ps = {k: summaries[k]["pass_speed"] for k in ("data", "shuffled", "rw")}
    results["pass_gap_shuffled_vs_random_walk_pts"] = 100 * (ps["shuffled"] - ps["rw"])
    results["pass_gap_data_vs_random_walk_pts"] = 100 * (ps["data"] - ps["rw"])
    results["pass_gap_data_vs_shuffled_pts"] = 100 * (ps["data"] - ps["shuffled"])

    for name, fit in fits.items():
        b = np.asarray(fit.b).ravel()
        hl = np.asarray(fit.half_life).ravel()[(b > 0) & (b < 1)]
        results[f"{name}_share_half_life_above_plot_limit"] = float((hl > HL_XLIM).mean())
    results["half_life_plot_limit_days"] = HL_XLIM

    grid_b = []
    for h in GRID_HALF_LIVES:
        fit = fits.get(f"ou{h}")
        if fit is None:
            fit = fit_ar1(paths_from_increments(ou_increments(n_sim, L, h, rng)))
        grid_b.append(float(np.median(fit.b)))
        results[f"ou_median_b_{h}"] = grid_b[-1]
    target = summaries["data"]["median_b"]
    results["indirect_true_half_life_days"] = indirect_half_life(
        np.array(GRID_HALF_LIVES), np.array(grid_b), rw_b, target
    )
    results["indirect_grid_half_life_min"] = GRID_HALF_LIVES[0]
    results["indirect_grid_half_life_max"] = GRID_HALF_LIVES[-1]
    results["n_grid_paths_per_point"] = n_sim
    results["indirect_random_walk_median_b"] = rw_b

    figstyle.write_results("fig3", results)
    plot(fits, summaries, cfg, L, results)


LABELS = {
    "data": "Data (S&P 500 residuals)",
    "rw": "Random walk (null)",
    "shuffled": "Data, shuffled within window",
    "ou10": "OU, true half-life 10 trading days",
}
COLOURS = {
    "data": figstyle.SERIES[0],
    "shuffled": figstyle.SERIES[1],
    "ou5": figstyle.SERIES[2],
    "ou10": figstyle.SERIES[2],
    "ou15": figstyle.SERIES[2],
    "rw": figstyle.MUTED,
}


def filter_text(cfg, L) -> str:
    frac = cfg.ou.max_reversion_time_frac
    frac_txt = "L/2" if frac == 0.5 else f"{frac:g}·L"
    limit = frac * L
    return (f"validity filter: 0 < b < 1 and\n1/κ ≤ {frac_txt} = {limit:g} trading days,\n"
            f"i.e. half-life ≤ {limit * np.log(2.0):.1f} trading days")


def plot(fits, summaries, cfg, L, results) -> None:
    fig = plt.figure(figsize=(11, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.42, wspace=0.17)
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0.22)
    ax_a, ax_b = fig.add_subplot(gs_top[0, 0]), fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1], sharey=ax_c)
    order = ("rw", "data", "shuffled", "ou10")

    limit = cfg.ou.max_reversion_time_frac * L * np.log(2.0)
    for name in order:
        dens = hl_density(fits[name])
        if name == "rw":
            ax_a.stairs(dens, HL_BINS, fill=True, color=COLOURS[name], alpha=0.45,
                        label=LABELS[name])
        else:
            ax_a.stairs(dens, HL_BINS, color=COLOURS[name], linewidth=1.8, label=LABELS[name])
    ymax = ax_a.get_ylim()[1]
    ax_a.set_ylim(0, ymax)
    ax_a.vlines(limit, 0, ymax * 0.6, color=figstyle.TEXT_SECONDARY, linestyle="--",
                linewidth=1.0)
    ax_a.text(limit + 0.3, ymax * 0.58, filter_text(cfg, L), va="top", ha="left",
              fontsize=8, color=figstyle.TEXT_SECONDARY)
    ax_a.set_xlim(0, HL_XLIM)
    ax_a.set_xticks(np.arange(0, HL_XLIM + 1, 2))
    above = results["data_share_half_life_above_plot_limit"]
    ax_a.set_xlabel(f"Estimated half-life (trading days), fits with 0 < b < 1\n"
                    f"(data: {above:.1%} of these fits lie beyond {HL_XLIM:g} trading days, not shown)")
    ax_a.set_ylabel("Density (per trading day)")
    ax_a.set_title("(a) Estimated half-life")
    ax_a.legend(loc="upper right", fontsize=8.5)

    for name in order:
        b = np.sort(np.asarray(fits[name].b)[np.isfinite(fits[name].b)])
        y = np.arange(1, b.size + 1) / b.size
        keep = (b >= B_RANGE[0] - 0.05) & (b <= B_RANGE[1] + 0.05)
        idx = np.unique(np.linspace(0, keep.sum() - 1, 4000).astype(int))
        bb, yy = b[keep][idx], y[keep][idx]
        if name == "rw":
            ax_b.fill_between(bb, 0, yy, step="post", color=COLOURS[name], alpha=0.30,
                              linewidth=0)
            ax_b.step(bb, yy, where="post", color=COLOURS[name], linewidth=1.2,
                      label=LABELS[name])
        else:
            ax_b.step(bb, yy, where="post", color=COLOURS[name], linewidth=1.8,
                      label=LABELS[name])
    ax_b.axvline(1.0, color=figstyle.TEXT_SECONDARY, linestyle="--", linewidth=1.0)
    ax_b.text(0.99, 0.04, "b = 1\n(unit root)", ha="right", va="bottom", fontsize=8.5,
              color=figstyle.TEXT_SECONDARY)
    ax_b.text(
        0.42, 0.70,
        "largest vertical gap between curves\n"
        f"data vs random walk: {100 * results['ks_distance_b_data_vs_rw']:.1f} pts\n"
        f"data vs shuffled: {100 * results['ks_distance_b_data_vs_shuffled']:.1f} pts\n"
        f"shuffled vs random walk: {100 * results['ks_distance_b_shuffled_vs_rw']:.1f} pts",
        ha="left", va="top", fontsize=8, color=figstyle.TEXT_SECONDARY,
    )
    ax_b.set_xlim(*B_RANGE)
    ax_b.set_ylim(0, 1)
    ax_b.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_b.set_xlabel("Estimated AR(1) slope b")
    ax_b.set_ylabel("Share of windows with slope ≤ b")
    ax_b.set_title("(b) Distribution function of the slope")
    ax_b.legend(loc="upper left", fontsize=8.5)

    groups = [
        ("data", "Data"),
        ("shuffled", "Data shuffled"),
        ("rw", "Random walk"),
        ("ou5", "OU, true half-life 5"),
        ("ou10", "OU, true half-life 10"),
        ("ou15", "OU, true half-life 15"),
    ]
    ypos = np.arange(len(groups))[::-1].astype(float)
    labels = [f"{lab}\n(n = {summaries[g]['n']:,})" for g, lab in groups]
    colours = [COLOURS[g] for g, _ in groups]
    panels = [
        (ax_c, "pass_speed", "(c) Pass the validity filter",
         f"Share of windows (1/κ ≤ {cfg.ou.max_reversion_time_frac * L:g} trading days)"),
        (ax_d, "pass_r2", f"(d) Pass R² above {cfg.ou.gpz_min_r2:g}",
         f"Share of windows (R² > {cfg.ou.gpz_min_r2:g})"),
    ]
    for ax, key, title, xlabel in panels:
        vals = np.array([summaries[g][key] for g, _ in groups])
        ax.barh(ypos, vals, height=0.62, color=colours)
        for y, v in zip(ypos, vals, strict=True):
            ax.text(v + 0.012, y, f"{v:.1%}", va="center", ha="left", fontsize=8.5,
                    color=figstyle.TEXT)
        ax.set_xlim(0, 1.0)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_clip_on(False)
    ax_c.set_yticks(ypos, labels, fontsize=8.5)
    ax_c.set_ylabel("Source (OU half-lives in trading days)")
    ax_d.tick_params(axis="y", labelleft=False)
    for ax in (ax_c, ax_d):
        for t in ax.texts:
            t.set_clip_on(False)

    figstyle.save(fig, "figures/fig3_halflife.png")


if __name__ == "__main__":
    main()
