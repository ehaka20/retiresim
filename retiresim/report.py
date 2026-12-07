"""
report.py

Turns simulation results into text and CSV output. Kept separate from the
web interface so the same formatting can be tested directly.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from retiresim.engine import ScenarioConfig, SimulationResult
from retiresim.statistics import SummaryStats


def format_currency(value: float) -> str:
    """1234567.8 -> '$1,234,568'"""
    return f"${value:,.0f}"


def outlook_label(success_probability: float) -> str:
    """Plain-language rating for the headline result."""
    if success_probability >= 0.85:
        return "Strong"
    if success_probability >= 0.70:
        return "Moderate"
    return "At risk"


def build_summary_text(
    config: ScenarioConfig,
    summary: SummaryStats,
    model_label: str,
    strategy_label: str,
) -> str:
    """Multi-line plain-text summary of one simulation run."""
    lines = [
        "RetireSim results",
        "=================",
        f"Starting balance:   {format_currency(config.starting_balance)}",
        f"Stock allocation:   {config.stock_allocation * 100:.0f}%",
        f"Years:              {config.n_years}",
        f"Simulations:        {config.n_paths:,}",
        f"Return model:       {model_label}",
        f"Withdrawal:         {strategy_label}",
        "",
        f"Chance the money lasts {config.n_years} years: "
        f"{summary.success_probability * 100:.1f}% ({outlook_label(summary.success_probability)})",
        f"Paths that ran out: {summary.n_failed:,} of {summary.n_paths:,}",
    ]
    if summary.median_depletion_year is not None:
        lines.append(f"Median year of depletion (failed paths): year {summary.median_depletion_year:.0f}")
    lines += [
        f"Average max drawdown: {summary.average_max_drawdown * 100:.1f}%",
        f"Worst max drawdown:   {summary.worst_max_drawdown * 100:.1f}%",
        "",
        "Ending balance percentiles:",
    ]
    for p, value in summary.ending_percentiles.items():
        lines.append(f"  {p}th: {format_currency(value)}")
    return "\n".join(lines)


def results_to_csv(
    result: SimulationResult,
    percentiles_over_time: dict[int, np.ndarray],
) -> str:
    """CSV with one row per year (0 = start) and one column per percentile."""
    years = np.arange(result.balances.shape[1])
    df = pd.DataFrame({"year": years})
    for p, values in percentiles_over_time.items():
        df[f"p{p}"] = np.round(values, 2)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Extended reporting
# ---------------------------------------------------------------------------
def outlook_detail(success_probability: float) -> str:
    """One sentence that explains the rating in plain language."""
    if success_probability >= 0.90:
        return "The plan holds up in nearly every simulated future."
    if success_probability >= 0.85:
        return "The plan holds up in most simulated futures, with a thin margin in the worst ones."
    if success_probability >= 0.70:
        return "The plan works in most futures, but a poor market start could break it."
    return "In many simulated futures the money runs out. Spend less, work longer, or add income."


def yearly_table(result, bands=(10, 50, 90)):
    """Per-year dataframe (today's dollars): balance percentiles and median cash flows."""
    import numpy as np
    n = result.balances.shape[1]
    real_bal = result.real_balances
    df = pd.DataFrame({"year": np.arange(n)})
    for p in bands:
        df[f"balance_p{p}"] = np.round(np.percentile(real_bal, p, axis=0), 0)
    for name in ("spending", "income", "withdrawals", "taxes", "fees", "contributions", "shortfall"):
        arr = getattr(result, name)
        if arr is not None:
            vals = np.median(result.real(arr), axis=0)
            df[f"median_{name}"] = np.concatenate([[np.nan], np.round(vals, 0)])
    return df


def yearly_csv(result) -> str:
    buffer = io.StringIO()
    yearly_table(result).to_csv(buffer, index=False)
    return buffer.getvalue()


def build_html_report(plan, stats, strategy_label: str, model_label: str, data_note: str) -> str:
    """A single self-contained HTML page the user can save, print, or send."""
    p = stats.success_probability
    lo, hi = stats.success_interval
    rows = "".join(
        f"<tr><td>{k}th percentile</td><td>{format_currency(v)}</td></tr>"
        for k, v in stats.ending_real_percentiles.items())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>RetireSim report</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 20px;color:#14212e}}
h1{{font-size:28px}}table{{border-collapse:collapse;width:100%}}td{{padding:6px 0;border-bottom:1px solid #e1e0d9}}
td+td{{text-align:right}}.big{{font-size:44px;font-weight:700;color:#184f95}}.note{{color:#52514e;font-size:14px}}</style></head>
<body><h1>RetireSim report</h1>
<p class="big">{p * 100:.0f}%</p>
<p>Chance the money lasts {plan.n_years} years ({outlook_label(p)}). {outlook_detail(p)}
The 95% confidence range on that estimate, given {stats.n_paths:,} simulations, is {lo * 100:.1f}% to {hi * 100:.1f}%.</p>
<h2>The plan</h2><table>
<tr><td>Starting balance</td><td>{format_currency(plan.starting_balance)}</td></tr>
<tr><td>First-year spending (today's dollars)</td><td>{format_currency(plan.annual_spending)}</td></tr>
<tr><td>Years simulated</td><td>{plan.n_years} ({plan.accumulation_years} saving)</td></tr>
<tr><td>Stocks / bonds</td><td>{plan.stock_allocation * 100:.0f}% / {(1 - plan.stock_allocation) * 100:.0f}%</td></tr>
<tr><td>Annual fees</td><td>{plan.annual_fee * 100:.2f}%</td></tr>
<tr><td>Spending strategy</td><td>{strategy_label}</td></tr>
<tr><td>Return model</td><td>{model_label}</td></tr></table>
<h2>Ending balance, today's dollars</h2><table>{rows}</table>
<h2>Averages over the plan</h2><table>
<tr><td>Average yearly spending</td><td>{format_currency(stats.average_real_spending)}</td></tr>
<tr><td>Lifetime taxes</td><td>{format_currency(stats.total_taxes_real)}</td></tr>
<tr><td>Lifetime fees</td><td>{format_currency(stats.total_fees_real)}</td></tr></table>
<p class="note">Data: {data_note}. This is an educational simulation, not financial advice.
Past returns do not guarantee future results.</p></body></html>"""
