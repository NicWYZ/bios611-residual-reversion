"""Figure 4: summed daily return of the two rules before costs and after 5 and 10 bp a
side, and the annualised Sharpe ratio against the per-side cost with the break-even cost.

Reads data/derived; writes figures/fig4_returns.png and results/fig4.json.
"""

from __future__ import annotations

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from residarb import figstyle
from residarb.book import delayed_gross_returns, net_returns
from residarb.config import load_config
from residarb.perf import (
    TRADING_DAYS,
    bootstrap_ci,
    breakeven_bps,
    charged,
    max_drawdown,
    sharpe,
    yearly_table,
)
from residarb.pipeline import load_study

RULES = {"reversal": "Reversal rule", "threshold": "Threshold rule"}
SHADES = (1.0, 0.65, 0.4)
PLOTTED_BPS = (5.0, 10.0)
COST_GRID = np.round(np.arange(0.0, 20.0 + 1e-9, 0.1), 1)
SEED = 0
MEAN_BLOCK = 21
N_BOOT = 2000
YLIM_MARGIN_LOW = 0.25
YLIM_MARGIN_HIGH = 0.05
X_PAD_LEFT = 0.6
MARKER_OFFSETS = (-0.15, 0.15)
MINUS = "−"
DELAY_DAYS = 1


def _bps_key(bps: float) -> str:
    return f"{bps:g}".replace(".", "p")


def _signed(v: float, fmt: str = ".1f") -> str:
    return f"{v:{fmt}}".replace("-", MINUS)


def shade(color: str, share: float) -> tuple[float, float, float]:
    r, g, b = to_rgb(color)
    return (1 - share + share * r, 1 - share + share * g, 1 - share + share * b)


def _ci(out: dict, key: str, x, stat=sharpe) -> None:
    lo, hi, dropped = bootstrap_ci(x, stat, MEAN_BLOCK, N_BOOT, seed=SEED, return_n_dropped=True)
    out[f"{key}_ci_lo"], out[f"{key}_ci_hi"], out[f"{key}_ci_n_dropped"] = lo, hi, dropped


def breakeven_status(be: float) -> str:
    """Where the break-even sits against the plotted cost grid."""
    if not np.isfinite(be):
        return "undefined"
    if be < COST_GRID[0]:
        return "below_grid"
    if be > COST_GRID[-1]:
        return "above_grid"
    return "inside_grid"


def delay_numbers(name: str, book, ret: np.ndarray, mask: np.ndarray) -> dict:
    """Gross numbers of one rule with its book executed ``DELAY_DAYS`` late."""
    late = delayed_gross_returns(book.weights, ret, DELAY_DAYS)[mask]
    lo, hi = bootstrap_ci(late, sharpe, MEAN_BLOCK, N_BOOT, seed=SEED)
    on_time = float(book.gross_ret[mask].mean())
    return {
        f"{name}_mean_gross_share_lost_delay1": (
            float(1.0 - late.mean() / on_time) if on_time != 0 else None
        ),
        f"{name}_sharpe_gross_delay1": sharpe(late),
        f"{name}_sharpe_gross_delay1_ci_lo": lo,
        f"{name}_sharpe_gross_delay1_ci_hi": hi,
        f"{name}_mean_gross_annual_delay1": float(late.mean() * TRADING_DAYS),
    }


def rule_numbers(name, book, mask, dates, cfg) -> tuple[dict, dict]:
    """The numbers of one rule over the report period, and its plotted series."""
    borrow = cfg.costs.borrow_annual
    gross = book.gross_ret[mask]
    net = {bps: net_returns(book, bps, borrow)[mask] for bps in PLOTTED_BPS}
    out: dict[str, float | int | str] = {"days": int(mask.sum())}
    out["days_with_book"] = int((np.abs(book.weights[mask]).sum(axis=1) > 0).sum())

    out["sharpe_gross"] = sharpe(gross)
    _ci(out, "sharpe_gross", gross)
    for bps in cfg.costs.sensitivity_bps:
        out[f"sharpe_net_{_bps_key(bps)}"] = sharpe(net_returns(book, bps, borrow)[mask])
    for bps in PLOTTED_BPS:
        _ci(out, f"sharpe_net_{_bps_key(bps)}", net[bps])

    # "charged" quantities are lagged one day, as the costs are.
    out["mean_gross_annual"] = float(gross.mean() * TRADING_DAYS)
    out["vol_gross_annual"] = float(gross.std(ddof=1) * np.sqrt(TRADING_DAYS))
    out["mean_turnover_charged"] = float(charged(book.turnover)[mask].mean())
    out["mean_short_notional_charged"] = float(charged(book.short)[mask].mean())
    out["borrow_cost_annual"] = float(borrow * out["mean_short_notional_charged"])
    out["breakeven_bps"] = breakeven_bps(book, mask, borrow)
    out["breakeven_status"] = breakeven_status(out["breakeven_bps"])
    out["mean_turnover_decision_day"] = float(book.turnover[mask].mean())
    out["mean_short_notional_decision_day"] = float(book.short[mask].mean())
    out["mean_n_long"] = float(book.n_long[mask].mean())
    out["mean_n_short"] = float(book.n_short[mask].mean())

    for bps in PLOTTED_BPS:
        out[f"mean_net_{_bps_key(bps)}_annual"] = float(net[bps].mean() * TRADING_DAYS)
    out["max_drawdown_gross"] = max_drawdown(gross)
    out["max_drawdown_net_5"] = max_drawdown(net[5.0])
    out["cum_gross"] = float(gross.sum())
    for bps in PLOTTED_BPS:
        out[f"cum_net_{_bps_key(bps)}"] = float(net[bps].sum())

    in_2020 = np.asarray(dates[mask].year == 2020)
    out["cum_gross_2020"] = float(gross[in_2020].sum())
    out["cum_gross_share_2020"] = (
        float(out["cum_gross_2020"] / out["cum_gross"]) if out["cum_gross"] != 0 else float("nan")
    )
    out["sharpe_gross_ex_2020"] = sharpe(gross[~in_2020])
    big = book.big_move_ret[mask]
    out["cum_big_move"] = float(big.sum())
    out["days_with_big_move"] = int((big != 0).sum())
    out["sharpe_gross_ex_big_moves"] = sharpe(gross - big)
    out["n_missing_held_total"] = int(book.n_missing_held[mask].sum())

    table = yearly_table(dates[mask], {"gross": gross, "net5": net[5.0]})
    for year, row in table.iterrows():
        out[f"sharpe_gross_{year}"] = row["gross_sharpe"]
        out[f"sharpe_net5_{year}"] = row["net5_sharpe"]
        out[f"days_{year}"] = int(row["days"])

    curve = np.array([sharpe(net_returns(book, c, borrow)[mask]) for c in COST_GRID])
    out["sharpe_net_grid_end"] = float(curve[-1])
    series = {"gross": gross, **net, "curve": curve}
    return {f"{name}_{k}": v for k, v in out.items()}, series


def _end_labels(ax, x, y_values, labels) -> None:
    span = np.diff(ax.get_ylim())[0]
    placed: list[float] = []
    for i in np.argsort(y_values):
        y = y_values[i]
        if placed and y - placed[-1] < 0.065 * span:
            y = placed[-1] + 0.065 * span
        placed.append(y)
        ax.annotate(
            labels[i],
            xy=(x, y),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.5,
            color=figstyle.TEXT,
            annotation_clip=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    cfg = load_config(parser.parse_args().config)
    figstyle.apply()

    study = load_study("data/derived", signals=False, books=True)
    dates = pd.DatetimeIndex(study.dates)
    mask = np.asarray(dates >= pd.Timestamp(cfg.walkforward.first_test_date))
    d = dates[mask]

    numbers: dict[str, float | int | str] = {
        "start": d[0].date().isoformat(),
        "end": d[-1].date().isoformat(),
        "n_days": int(mask.sum()),
        "borrow_annual": cfg.costs.borrow_annual,
        "bootstrap_mean_block": MEAN_BLOCK,
        "bootstrap_n": N_BOOT,
        "bootstrap_seed": SEED,
        "sharpe_note": (
            "sharpe_gross is the annualised Sharpe ratio of the daily return before trading "
            "costs and before the borrow fee; sharpe_net_0 is at zero trading cost but "
            "still carries the borrow fee on the short notional."
        ),
        "sum_note": (
            "Cumulative returns and drawdowns are running sums of daily returns of a $1 "
            "book, not compounded, so a drawdown can exceed 100% and one year's share of "
            "the total can exceed 1."
        ),
        "delay_note": (
            "The delay1 numbers are the gross daily returns of the book decided at the "
            "close of day t applied to the returns of day t+2 instead of t+1 (a held stock "
            "with no return earns 0), over the report-period days on which the return is "
            "earned, with the same Sharpe definition and bootstrap as sharpe_gross."
        ),
    }
    series = {}
    for name in RULES:
        nums, s = rule_numbers(name, study.books[name], mask, dates, cfg)
        numbers.update(nums)
        numbers.update(delay_numbers(name, study.books[name], study.ret, mask))
        series[name] = s
    g = np.column_stack([series["reversal"]["gross"], series["threshold"]["gross"]])
    numbers["corr_gross"] = float(np.corrcoef(g[:, 0], g[:, 1])[0, 1])
    _ci(numbers, "corr_gross", g, lambda m: np.corrcoef(m[:, 0], m[:, 1])[0, 1])

    labels = ["Before costs"] + [f"After {b:g} bp a side" for b in PLOTTED_BPS]
    short_labels = ["gross"] + [f"{b:g} bp" for b in PLOTTED_BPS]
    keys = ["gross", *PLOTTED_BPS]

    fig = plt.figure(figsize=(10.5, 8.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], hspace=0.32, wspace=0.36)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    ax_c = fig.add_subplot(grid[1, :])

    for i, (letter, ax, (name, title)) in enumerate(zip("ab", axes, RULES.items(), strict=True)):
        ends = []
        colors = [shade(figstyle.SERIES[i], s) for s in SHADES]
        for key, label, color in zip(keys, labels, colors, strict=True):
            cum = np.cumsum(series[name][key]) * 100
            ax.plot(d, cum, color=color, lw=1.4, label=label)
            ends.append(cum[-1])
        ax.axhline(0, color=figstyle.MUTED, lw=0.8, ls="--", zorder=1)
        ax.set_title(f"({letter}) {title}: summed daily return", fontsize=10.5)
        ax.set_ylabel("Sum of daily returns (% of a $1 book, not compounded)", fontsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.xaxis.set_major_locator(mdates.YearLocator(4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(d[0], d[-1])
        ax.legend(loc="upper left" if letter == "a" else "lower left")
        _end_labels(ax, d[-1], np.array(ends), short_labels)

    rev = series["reversal"]["curve"]
    tops = [numbers[f"{n}_sharpe_gross_ci_hi"] for n in RULES]
    bottoms = [numbers[f"{n}_sharpe_gross_ci_lo"] for n in RULES]
    y_lo_data = min(np.nanmin(rev), *bottoms)
    y_hi_data = max(np.nanmax(rev), *tops)
    span = y_hi_data - y_lo_data
    y_lo = y_lo_data - YLIM_MARGIN_LOW * span
    y_hi = y_hi_data + YLIM_MARGIN_HIGH * span
    numbers["panel_c_ylim_lo"], numbers["panel_c_ylim_hi"] = float(y_lo), float(y_hi)

    x_offsets = MARKER_OFFSETS
    n_notes = 0
    for i, (name, title) in enumerate(RULES.items()):
        color = figstyle.SERIES[i]
        curve = series[name]["curve"]
        ax_c.plot(COST_GRID, curve, color=color, lw=1.8, label=title)
        sg = numbers[f"{name}_sharpe_gross"]
        lo, hi = numbers[f"{name}_sharpe_gross_ci_lo"], numbers[f"{name}_sharpe_gross_ci_hi"]
        ax_c.errorbar(
            [x_offsets[i]],
            [sg],
            yerr=[[sg - lo], [hi - sg]],
            fmt="o",
            color=color,
            ms=6,
            elinewidth=1.6,
            capsize=3,
            zorder=5,
        )
        below = np.flatnonzero(curve < y_lo)
        if below.size:
            x_exit = COST_GRID[below[0]]
            numbers[f"{name}_panel_c_exit_bps"] = float(x_exit)
            ax_c.annotate(
                f"{title.split()[0]} rule continues to {_signed(curve[-1])} at "
                f"{COST_GRID[-1]:g} bp",
                xy=(x_exit, y_lo),
                xytext=(8, 10),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=9,
                color=figstyle.TEXT,
            )
        be = numbers[f"{name}_breakeven_bps"]
        status = numbers[f"{name}_breakeven_status"]
        short = title.split()[0]
        if status == "inside_grid":
            ax_c.plot([be], [0.0], "o", color=color, ms=7, zorder=4)
            ax_c.annotate(
                f"{short} break-even\n{be:.1f} bp",
                xy=(be, 0.0),
                xytext=(4, -28),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=9,
                color=figstyle.TEXT,
            )
        else:
            if status == "below_grid":
                note = (
                    f"{short} rule: no break-even; the borrow fee alone\n"
                    "exceeds its return before costs"
                )
            elif status == "undefined":
                note = f"{short} rule: break-even undefined (no turnover)"
            else:
                note = f"{short} rule: break-even above {COST_GRID[-1]:g} bp ({be:.1f} bp)"
            ax_c.annotate(
                note,
                xy=(0.30, 0.84 - 0.12 * n_notes),
                xycoords="axes fraction",
                ha="left",
                va="center",
                fontsize=9,
                color=figstyle.TEXT,
            )
            n_notes += 1
    ax_c.annotate(
        "before costs and borrow fee\n(95% interval)",
        xy=(x_offsets[0], numbers["reversal_sharpe_gross"]),
        xytext=(14, 12),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color=figstyle.TEXT,
        annotation_clip=False,
    )
    ax_c.axhline(0, color=figstyle.MUTED, lw=0.8, ls="--", zorder=1)
    ax_c.set_xlim(COST_GRID[0] - X_PAD_LEFT, COST_GRID[-1])
    ax_c.set_ylim(y_lo, y_hi)
    ax_c.set_xlabel(
        "Trading cost per side (basis points of traded notional); the curves include the borrow fee"
    )
    ax_c.set_ylabel("Annualised Sharpe ratio")
    ax_c.xaxis.set_major_locator(MultipleLocator(2))
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_c.yaxis.set_major_locator(MultipleLocator(1))
    ax_c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _signed(v, "g")))
    ax_c.set_title("(c) Sharpe ratio against the trading cost, both rules", fontsize=10.5)
    ax_c.legend(loc="upper right")

    figstyle.save(fig, "figures/fig4_returns.png")
    figstyle.write_results("fig4", numbers)
    for name in RULES:
        print(
            f"{name}: Sharpe gross {numbers[f'{name}_sharpe_gross']:.2f}, "
            f"net 5bp {numbers[f'{name}_sharpe_net_5']:.2f}, "
            f"break-even {numbers[f'{name}_breakeven_bps']:.2f} bp, "
            f"charged turnover {numbers[f'{name}_mean_turnover_charged']:.4f}"
        )


if __name__ == "__main__":
    main()
