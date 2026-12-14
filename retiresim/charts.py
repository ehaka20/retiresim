"""
charts.py

All matplotlib figure-building code lives here, separate from the web
interface, so the charts can be tested without running Streamlit. Every
function returns a matplotlib Figure.

Figures are built with the Figure class directly (not pyplot) so no global
state builds up when the web app redraws charts on every click.

Colors come from a palette checked for color-blind safety (blue, orange,
aqua in that order). Series are labelled directly on the chart as well as
in a legend, so color is never the only way to tell them apart.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from retiresim.engine import SimulationResult
from retiresim.sequence_risk import SequenceGroup
from retiresim.sweep import SweepPoint

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE, ORANGE, AQUA = "#12705c", "#e4572e", "#f4a62a"
BLUE_DEEP, BLUE_MID, BLUE_SOFT = "#0a3d34", "#4fb597", "#cfe9df"
GOOD, CRITICAL = "#1f9d6b", "#e4572e"
DARK_BLUE = BLUE_DEEP
RED = CRITICAL
GREEN = GOOD
GRID_ALPHA = 0.25
SERIES = (BLUE, ORANGE, AQUA)


def _money(value: float, _position=None) -> str:
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1_000_000:
        return f"{sign}${v / 1_000_000:,.1f}M".replace(".0M", "M")
    if v >= 1000:
        return f"{sign}${v / 1000:,.0f}k"
    return f"{sign}${v:,.0f}"


_dollars_thousands = _money


def _percent(value: float, _position=None) -> str:
    return f"{value:.0f}%"


def _canvas(width=8.0, height=4.4):
    fig = Figure(figsize=(width, height), facecolor=SURFACE)
    ax = fig.subplots()
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _label(ax, x, y, text, color=INK_2, **kw):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=color, **kw)


def _label_group(ax, items, min_gap=0.075):
    """Draw end-of-line labels and push apart any that would overlap.

    items: (x, y, text, color) tuples. Labels are spread in axes-fraction space
    so that neighbours are at least min_gap of the axis height apart.
    """
    lo, hi = ax.get_ylim()
    span = (hi - lo) or 1.0
    order = sorted(range(len(items)), key=lambda i: items[i][1])
    fracs = [(items[i][1] - lo) / span for i in order]
    for k in range(1, len(fracs)):
        fracs[k] = max(fracs[k], fracs[k - 1] + min_gap)
    overflow = fracs[-1] - 0.97
    if overflow > 0:
        fracs = [f - overflow for f in fracs]
        for k in range(len(fracs) - 2, -1, -1):
            fracs[k] = min(fracs[k], fracs[k + 1] - min_gap)
    for f, i in zip(fracs, order):
        x, _y, text, color = items[i]
        _label(ax, x, lo + f * span, text, color)


def _finish(fig, ax, title=None, xlabel=None, ylabel=None, right_pad=0.0):
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    fig.tight_layout()
    if right_pad:
        fig.subplots_adjust(right=1 - right_pad)
    return fig


def fan_chart(result: SimulationResult, percentiles_over_time: dict[int, np.ndarray],
              title: str = "Portfolio balance over time",
              baseline: dict[int, np.ndarray] | None = None) -> Figure:
    """Median line with 25-75 and 10-90 percentile bands over time."""
    fig, ax = _canvas()
    years = np.arange(result.balances.shape[1])
    p = percentiles_over_time
    ax.fill_between(years, p[10], p[90], color=BLUE_SOFT, linewidth=0, label="10th to 90th percentile")
    ax.fill_between(years, p[25], p[75], color=BLUE_MID, alpha=0.55, linewidth=0, label="25th to 75th percentile")
    ax.plot(years, p[50], color=BLUE_DEEP, linewidth=2, label="Median")
    if baseline is not None and len(baseline[50]) == len(years):
        ghost = (0, (4, 3))
        ax.plot(years, baseline[90], color=ORANGE, linewidth=1.2, linestyle=ghost, alpha=0.8)
        ax.plot(years, baseline[10], color=ORANGE, linewidth=1.2, linestyle=ghost, alpha=0.8)
        ax.plot(years, baseline[50], color=ORANGE, linewidth=1.8, linestyle=ghost, label="Pinned plan (median, 10th, 90th)")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(_money))
    _label(ax, years[-1], p[90][-1], "90th", MUTED)
    _label(ax, years[-1], p[50][-1], "Median", BLUE_DEEP)
    _label(ax, years[-1], max(p[10][-1], ax.get_ylim()[1] * 0.03), "10th", MUTED)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)
    return _finish(fig, ax, title, "Year", None, right_pad=0.06)


def histogram(result: SimulationResult, real: bool = False, cumulative: bool = False) -> Figure:
    """Distribution of ending balances across all simulated paths.

    With cumulative=True it shows the share of futures that end at or below
    each balance, so any dollar amount can be read off as a probability."""
    fig, ax = _canvas()
    data = result.real_balances[:, -1] if real else result.balances[:, -1]
    suffix = " (today's dollars)" if real else ""
    if cumulative:
        xs = np.sort(data)
        ys = np.arange(1, len(xs) + 1) / len(xs) * 100
        ax.plot(xs, ys, color=BLUE, linewidth=2)
        for q in (10, 50, 90):
            v = float(np.percentile(data, q))
            ax.plot([v, v], [0, q], color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
            ax.plot([xs[0], v], [q, q], color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
            _label(ax, v, q + 3, f"{q}% end below {_money(v, None)}", BLUE_DEEP)
        ax.set_ylim(0, 105)
        ax.set_xlim(min(0.0, float(xs[0])), float(np.percentile(data, 99)) * 1.05 or 1.0)
        ax.xaxis.set_major_formatter(FuncFormatter(_money))
        ax.yaxis.set_major_formatter(FuncFormatter(_percent))
        return _finish(fig, ax, "Share of futures ending at or below each balance" + suffix,
                       "Ending balance", None)
    ax.hist(data, bins=50, color=BLUE, alpha=0.85, linewidth=0)
    ax.xaxis.set_major_formatter(FuncFormatter(_money))
    ax.axvline(np.median(data), color=BLUE_DEEP, linewidth=1.5)
    _label(ax, np.median(data), ax.get_ylim()[1] * 0.92, "Median", BLUE_DEEP)
    return _finish(fig, ax, "Distribution of ending balances" + (" (today's dollars)" if real else ""),
                   "Ending balance", "Simulated paths")


def sweep_chart(points: Sequence[SweepPoint], target_success: float | None = None) -> Figure:
    """Success probability against first-year withdrawal amount."""
    fig, ax = _canvas()
    amounts = [p.annual_withdrawal for p in points]
    success = [p.success_probability * 100 for p in points]
    ax.plot(amounts, success, color=BLUE, linewidth=2, marker="o", markersize=5,
            markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=1.5)
    if target_success is not None:
        ax.axhline(target_success * 100, color=ORANGE, linestyle=(0, (4, 3)), linewidth=1.2,
                   label=f"Target {target_success * 100:.0f}%")
        ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK_2)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(FuncFormatter(_money))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    return _finish(fig, ax, "Chance the money lasts, by withdrawal amount",
                   "First-year withdrawal", None)


def sequence_chart(groups: Sequence[SequenceGroup]) -> Figure:
    """Bar chart of success probability for each early-returns group."""
    fig, ax = _canvas()
    success = [g.success_probability * 100 for g in groups]
    bars = ax.bar(range(len(groups)), success, color=BLUE, width=0.62, linewidth=0)
    bars[0].set_color(CRITICAL)
    bars[-1].set_color(GOOD)
    for i, v in enumerate(success):
        ax.annotate(f"{v:.0f}%", (i, v), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=INK_2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.label for g in groups], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    return _finish(fig, ax, "Chance the money lasts, by how the first years went")


# ---------------------------------------------------------------------------
# Charts for the extended analysis
# ---------------------------------------------------------------------------
def depletion_chart(curve: np.ndarray, comparison: dict[str, np.ndarray] | None = None) -> Figure:
    """Share of simulated futures that have run out of money by each year."""
    fig, ax = _canvas()
    years = np.arange(len(curve))
    top = float(np.max(curve))
    if comparison:
        ax.plot(years, curve * 100, color=BLUE, linewidth=2.4, label="This plan", zorder=3)
        for i, (name, c) in enumerate(comparison.items(), start=1):
            ax.plot(np.arange(len(c)), c * 100, color=SERIES[i % 3], linewidth=2, label=name)
            top = max(top, float(np.max(c)))
        ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)
    else:
        ax.plot(years, curve * 100, color=BLUE, linewidth=2)
        _label(ax, years[-1], curve[-1] * 100, "This plan", BLUE)
    ax.set_ylim(0, max(10, top * 120))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    return _finish(fig, ax, "Chance the money has run out by each year", "Year", None,
                   right_pad=0 if comparison else 0.14)


def cashflow_chart(years, spending_p50, income_p50, withdrawal_p50, taxes_p50=None) -> Figure:
    """Median yearly sources of money in today's dollars (stacked) and spending line."""
    fig, ax = _canvas()
    years = np.asarray(years)
    parts = [("Guaranteed income", income_p50, AQUA), ("From portfolio", withdrawal_p50, BLUE)]
    bottom = np.zeros(len(years))
    for name, vals, color in parts:
        ax.bar(years, vals, bottom=bottom, color=color, width=0.78, linewidth=0, label=name)
        bottom = bottom + np.asarray(vals)
    ax.plot(years, spending_p50, color=INK, linewidth=1.5, label="Spending funded")
    ax.set_ylim(0, max(float(np.max(bottom)), float(np.max(spending_p50)), 1.0) * 1.25)
    ax.yaxis.set_major_formatter(FuncFormatter(_money))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2, ncol=3)
    return _finish(fig, ax, "Where each year's spending comes from (median, today's dollars)", "Year")


def spending_band_chart(years, bands: dict[int, np.ndarray]) -> Figure:
    """Spread of yearly spending across futures, in today's dollars."""
    fig, ax = _canvas()
    ax.fill_between(years, bands[10], bands[90], color=BLUE_SOFT, linewidth=0)
    ax.plot(years, bands[50], color=BLUE_DEEP, linewidth=2)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(_money))
    _label(ax, years[-1], bands[90][-1], "90th", MUTED)
    _label(ax, years[-1], bands[50][-1], "Median", BLUE_DEEP)
    _label(ax, years[-1], bands[10][-1], "10th", MUTED)
    return _finish(fig, ax, "Yearly spending across futures (today's dollars)", "Year", right_pad=0.07)


def tornado_chart(rows) -> Figure:
    """Success probability when each input moves down or up (SensitivityRow list)."""
    fig, ax = _canvas(height=3.6 + 0.2 * len(rows))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    base = rows[0].base_success * 100
    ordered = list(reversed(rows))
    for i, r in enumerate(ordered):
        lo, hi = r.low_success * 100, r.high_success * 100
        ax.barh(i, max(hi - lo, 0.6) if hi >= lo else lo - hi, left=min(lo, hi),
                height=0.5, color=BLUE, linewidth=0)
    ax.axvline(base, color=INK, linewidth=1)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels([f"{r.label}\n{r.low_label} / {r.high_label}" for r in ordered],
                       fontsize=9, color=INK_2)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.set_title(f"What moves the result (base case {base:.0f}%)", loc="left",
                 fontsize=11, color=INK, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def frontier_chart(allocations, probs, current: float | None = None) -> Figure:
    fig, ax = _canvas()
    ax.plot(np.asarray(allocations) * 100, np.asarray(probs) * 100, color=BLUE, linewidth=2,
            marker="o", markersize=5, markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=1.5)
    if current is not None:
        ax.axvline(current * 100, color=ORANGE, linestyle=(0, (4, 3)), linewidth=1.2)
        ax.annotate("Your mix", (current * 100, 5), xytext=(6, 0), textcoords="offset points",
                    fontsize=9, color=INK_2)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    return _finish(fig, ax, "Chance the money lasts, by share in stocks", "Stocks (% of portfolio)")


def strategy_chart(rows: dict[str, tuple[float, float]]) -> Figure:
    """rows: label -> (success %, average real spending). Bars of success with spending labelled."""
    fig, ax = _canvas()
    names = list(rows)
    vals = [rows[n][0] * 100 for n in names]
    ax.bar(range(len(names)), vals, color=BLUE, width=0.55, linewidth=0)
    for i, n in enumerate(names):
        ax.annotate(f"{vals[i]:.0f}%", (i, vals[i]), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=10, color=INK)
        ax.annotate(f"spends {_money(rows[n][1])}/yr", (i, 3), ha="center", fontsize=8.5, color="#ffffff")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    return _finish(fig, ax, "Chance the money lasts, by spending strategy")


def backtest_chart(start_years, ending_real, depleted) -> Figure:
    """Ending balance for retirees who started in each historical year."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = _canvas()
    start_years = np.asarray(start_years)
    depleted = np.asarray(depleted, dtype=bool)
    ax.bar(start_years[~depleted], np.asarray(ending_real)[~depleted], color=BLUE, width=0.75, linewidth=0)
    ax.yaxis.set_major_formatter(FuncFormatter(_money))
    ax.set_ylim(bottom=0)
    handles = [Patch(facecolor=BLUE, label="Money left after 30 years")]
    if depleted.any():
        # Starts that ran out have no bar to draw, so mark each one on the baseline.
        ax.plot(start_years[depleted], np.zeros(int(depleted.sum())), linestyle="none", marker="o",
                markersize=7, color=CRITICAL, markeredgecolor="white", markeredgewidth=1,
                clip_on=False, zorder=5)
        handles.append(Line2D([0], [0], linestyle="none", marker="o", markersize=7, color=CRITICAL,
                              markeredgecolor="white", label="Ran out of money"))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)
    return _finish(fig, ax, "Ending balance by retirement start year (today's dollars)", "Start year")


def mortgage_balance_chart(balances, extra_balances=None) -> Figure:
    """Amount still owed at the end of each year."""
    fig, ax = _canvas(height=3.8)
    years = np.arange(len(balances))
    ax.plot(years, balances, color=BLUE, linewidth=2)
    labels = [(years[-1], balances[-1], "Your loan", BLUE)]
    if extra_balances is not None:
        ax.plot(np.arange(len(extra_balances)), extra_balances, color=ORANGE, linewidth=2)
        labels.append((len(extra_balances) - 1, extra_balances[-1], "With extra", INK_2))
    ax.set_ylim(bottom=0)
    _label_group(ax, labels)
    ax.yaxis.set_major_formatter(FuncFormatter(_money))
    return _finish(fig, ax, "Amount still owed", "Year", right_pad=0.1)


def mortgage_split_chart(interest, principal) -> Figure:
    """Each year's payments split into interest and principal."""
    fig, ax = _canvas(height=3.8)
    years = np.arange(1, len(interest) + 1)
    ax.bar(years, principal, color=BLUE, width=0.78, linewidth=0, label="Principal")
    ax.bar(years, interest, bottom=principal, color=ORANGE, width=0.78, linewidth=0, label="Interest")
    ax.yaxis.set_major_formatter(FuncFormatter(_money))
    ax.set_ylim(0, float(np.max(principal + interest)) * 1.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2, ncol=2)
    return _finish(fig, ax, "Where each year's payments go", "Year")


def habit_chart(names: Sequence[str], values: Sequence[float], title: str) -> Figure:
    """Horizontal bars: what each redirected habit grows to."""
    fig, ax = _canvas(height=max(2.2, 0.75 * len(names) + 1.2))
    pos = np.arange(len(names))[::-1]
    ax.barh(pos, values, color=BLUE, height=0.55, linewidth=0)
    top = max(values) if len(values) and max(values) > 0 else 1.0
    for y, v in zip(pos, values):
        ax.text(v + top * 0.015, y, _money(v), va="center", fontsize=10, color=INK_2)
    ax.set_yticks(pos)
    ax.set_yticklabels(list(names), fontsize=10, color=INK_2)
    ax.set_xlim(0, top * 1.18)
    ax.xaxis.set_major_formatter(FuncFormatter(_money))
    ax.grid(axis="y", visible=False)
    return _finish(fig, ax, title, None)
