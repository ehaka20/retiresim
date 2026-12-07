"""
events.py

One-click life events. Each function returns a changed copy of a plan, so
the app can show how a curveball changes the result before the person
decides to keep it.
"""
from __future__ import annotations

from retiresim.engine import IncomeStream, LumpSum
from retiresim.scenario import Plan

LIFE_HAPPENS_AMOUNT = 15_000.0
PART_TIME_MONTHLY = 750.0


def life_happens(plan: Plan, amount: float = LIFE_HAPPENS_AMOUNT) -> Plan:
    """A sudden expense now (a new roof, a medical bill, a car breakdown)."""
    return plan.with_(lump_sums=(LumpSum("One-time expense", 0, amount),))


def pause_saving(plan: Plan, years: int = 5) -> Plan:
    """Stop saving for the first `years` saving years (childcare, a home purchase)."""
    if plan.accumulation_years == 0:
        raise ValueError("This plan has no saving years to pause.")
    return plan.with_(pause_start=0, pause_years=min(years, plan.accumulation_years), pause_keep=0.0)


def part_time_work(plan: Plan, monthly: float = PART_TIME_MONTHLY, years: int = 10) -> Plan:
    """Low-stress work in the first retirement years (tutoring, consulting, a golf course)."""
    start = plan.accumulation_years
    kept = tuple(s for s in plan.income_streams if s.name != "Other income")
    stream = IncomeStream("Other income", start, monthly * 12, True, end_year=min(start + years, plan.n_years))
    return plan.with_(income_streams=kept + (stream,))


def curveballs(plan: Plan) -> list[tuple[str, Plan]]:
    """The events that apply to this plan, each with the changed plan."""
    out = [("Life happens: a $15,000 expense now", life_happens(plan))]
    if plan.accumulation_years:
        out.append(("Pause saving for 5 years", pause_saving(plan)))
    out.append(("Part-time work: $750 a month for 10 years", part_time_work(plan)))
    out.append(("Returns 1 point lower every year", plan.with_(return_adjustment=plan.return_adjustment - 0.01)))
    return out
