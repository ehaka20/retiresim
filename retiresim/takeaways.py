"""
takeaways.py

Plain-English sentences that sit above the charts so the result is clear
without reading a chart. Each one comes from the simulation itself or from
simple math on the plan, and every dollar figure is in today's dollars.
"""
from __future__ import annotations

import numpy as np

from retiresim import finance
from retiresim.engine import SimulationResult
from retiresim.report import format_currency
from retiresim.return_models import SimulatedReturns
from retiresim.scenario import Plan

PAYCHECK_RATE = 0.04


def expected_real_return(plan: Plan, returns: SimulatedReturns) -> float:
    """Average yearly return after fees and inflation, from the simulated futures."""
    s = plan.stock_allocation
    nominal = (s * returns.stock_returns.mean() + (1 - s) * returns.bond_returns.mean()
               + plan.return_adjustment - plan.annual_fee)
    return finance.real_return(float(nominal), float(returns.inflation.mean()))


def savings_path(start: float, yearly_saving: list[float], real_rate: float) -> float:
    """Balance after saving each amount in the list, growing at a steady real rate."""
    balance = start
    for amount in yearly_saving:
        balance = (balance + amount) * (1 + real_rate)
    return balance


def cost_of_waiting(plan: Plan, real_rate: float, wait_years: int = 5) -> float | None:
    """Monthly retirement spending power lost by starting to save `wait_years` later.

    The retirement date stays the same, so waiting means fewer saving years.
    Returns None if the plan has too few saving years for the question to apply.
    """
    acc = plan.accumulation_years
    if acc < 2 or plan.annual_contribution + plan.annual_match <= 0:
        return None
    wait = min(wait_years, acc - 1)
    config = plan.to_config()
    savings = [config.saving_in_year(y) for y in range(acc)]
    now = savings_path(plan.starting_balance, savings, real_rate)
    later = savings_path(plan.starting_balance, [0.0] * wait + savings[:acc - wait], real_rate)
    return max(now - later, 0.0) * PAYCHECK_RATE / 12


def paycheck_sentence(plan: Plan, balance_at_retirement: float) -> str:
    """The retirement paycheck: portfolio at 4% plus income already flowing."""
    portfolio_month = balance_at_retirement * PAYCHECK_RATE / 12
    acc = plan.accumulation_years
    income_month = sum(
        s.annual_amount for s in plan.income_streams
        if s.start_year <= acc and (s.end_year is None or s.end_year > acc)) / 12
    total = portfolio_month + income_month
    planned = plan.annual_spending / 12
    share = total / planned * 100 if planned else 0.0
    when = "when you retire" if acc else "today"
    income_part = (f" plus {format_currency(income_month)} a month of income that has already started"
                   if income_month else "")
    verdict = ("enough to cover your planned spending" if total >= planned
               else f"{share:.0f}% of the {format_currency(planned)} a month you plan to spend")
    return (f"A typical future has about {format_currency(balance_at_retirement)} {when} "
            f"(today's dollars). Withdrawing 4% a year pays {format_currency(portfolio_month)} a month"
            f"{income_part}, a retirement paycheck of {format_currency(total)} a month: {verdict}.")


def growth_split_sentence(plan: Plan, result: SimulationResult) -> str | None:
    """How much of the balance at retirement you put in versus compound growth."""
    acc = plan.accumulation_years
    if acc == 0 or result.contributions is None:
        return None
    put_in = float(np.mean(np.sum(result.real(result.contributions)[:, :acc], axis=1)))
    balance = float(np.mean(result.real_balances[:, acc]))
    growth = balance - plan.starting_balance - put_in
    total_saving = plan.annual_contribution + plan.annual_match
    match_part = put_in * plan.annual_match / total_saving if total_saving else 0.0
    own = put_in - match_part
    text = (f"Over {acc} saving years you put in {format_currency(own)} from your own paychecks")
    if plan.annual_match > 0:
        text += f", your employer added {format_currency(match_part)}"
    text += (f", and growth added {format_currency(max(growth, 0))}"
             f" on top of the {format_currency(plan.starting_balance)} you started with.")
    return text


def build_takeaways(plan: Plan, result: SimulationResult, returns: SimulatedReturns) -> list[str]:
    acc = plan.accumulation_years
    balance = float(np.median(result.real_balances[:, acc]))
    lines = [paycheck_sentence(plan, balance)]
    split = growth_split_sentence(plan, result)
    if split:
        lines.append(split)
    wait = cost_of_waiting(plan, expected_real_return(plan, returns))
    if wait is not None:
        lines.append(f"Waiting 5 years to start saving would cost you roughly {format_currency(wait)} "
                     "a month of retirement spending power.")
    return lines
