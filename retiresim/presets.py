"""
presets.py

Ready-made starting points for the sidebar, and saving or loading a plan as
a small JSON file so a scenario can be shared or reopened later.
"""
from __future__ import annotations

import json

from retiresim.engine import FixedPayment, IncomeStream, LumpSum, TaxProfile
from retiresim.scenario import Plan

PRESETS: dict[str, Plan] = {
    "Just retired": Plan(
        starting_balance=1_200_000, annual_spending=62_000, n_years=30,
        stock_allocation=0.55, annual_fee=0.005,
        income_streams=(IncomeStream("Social Security", 5, 32_000, True),),
        taxes=TaxProfile(0.60, 0.15, 0.25, 0.14, 0.15, 0.5, 0.10)),
    "Ten years to go": Plan(
        starting_balance=650_000, annual_spending=60_000, n_years=40,
        accumulation_years=10, annual_contribution=28_000, contribution_growth=0.01,
        stock_allocation=0.75, glide_end_allocation=0.50, annual_fee=0.004,
        income_streams=(IncomeStream("Social Security", 17, 36_000, True),),
        taxes=TaxProfile(0.70, 0.20, 0.10, 0.14, 0.15, 0.5, 0.12)),
    "Retire early": Plan(
        starting_balance=1_600_000, annual_spending=58_000, n_years=45,
        stock_allocation=0.75, annual_fee=0.003, strategy="fixed_real",
        income_streams=(IncomeStream("Social Security", 17, 30_000, True),),
        taxes=TaxProfile(0.40, 0.30, 0.30, 0.12, 0.15, 0.5, 0.10)),
    "First job at 22": Plan(
        starting_balance=2_000, annual_spending=52_000, n_years=70,
        accumulation_years=43, annual_contribution=3_600, annual_match=1_350,
        contribution_growth=0.01, stock_allocation=0.90, glide_end_allocation=0.45,
        annual_fee=0.003,
        income_streams=(IncomeStream("Social Security", 46, 24_000, True),),
        taxes=TaxProfile(0.60, 0.20, 0.20, 0.14, 0.15, 0.5, 0.10)),
    "Homeowner with a mortgage": Plan(
        starting_balance=950_000, annual_spending=48_000, n_years=30,
        stock_allocation=0.55, annual_fee=0.005,
        income_streams=(IncomeStream("Social Security", 3, 30_000, True),
                        IncomeStream("Other income", 0, 12_000, True, end_year=8)),
        payments=(FixedPayment("Mortgage", 1_600 * 12, 0, 14),),
        taxes=TaxProfile(0.60, 0.15, 0.25, 0.14, 0.15, 0.5, 0.10)),
    "Pension and savings": Plan(
        starting_balance=500_000, annual_spending=52_000, n_years=30,
        stock_allocation=0.40, annual_fee=0.005,
        income_streams=(IncomeStream("Pension", 0, 24_000, False),
                        IncomeStream("Social Security", 3, 26_000, True)),
        taxes=TaxProfile(0.80, 0.10, 0.10, 0.12, 0.15, 0.5, 0.10)),
}


def plan_to_dict(plan: Plan) -> dict:
    d = {k: getattr(plan, k) for k in plan.__dataclass_fields__}
    d["strategy_params"] = dict(plan.strategy_params)
    d["model_params"] = {k: v for k, v in dict(plan.model_params).items()
                         if isinstance(v, (int, float, bool, str))}
    d["income_streams"] = [vars(s) for s in plan.income_streams]
    d["lump_sums"] = [vars(s) for s in plan.lump_sums]
    d["payments"] = [vars(s) for s in plan.payments]
    d["taxes"] = vars(plan.taxes)
    return d


def plan_from_dict(d: dict) -> Plan:
    d = dict(d)
    unknown = set(d) - set(Plan.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown setting(s) in scenario file: {', '.join(sorted(unknown))}")
    d["strategy_params"] = tuple(sorted(d.get("strategy_params", {}).items()))
    d["model_params"] = tuple(sorted(d.get("model_params", {}).items()))
    d["income_streams"] = tuple(IncomeStream(**s) for s in d.get("income_streams", []))
    d["lump_sums"] = tuple(LumpSum(**s) for s in d.get("lump_sums", []))
    d["payments"] = tuple(FixedPayment(**s) for s in d.get("payments", []))
    d["taxes"] = TaxProfile(**d.get("taxes", {}))
    d["stress"] = tuple(d.get("stress", ()))
    plan = Plan(**d)
    plan.to_config()          # validates ranges
    return plan


def plan_to_json(plan: Plan) -> str:
    return json.dumps(plan_to_dict(plan), indent=2)


def plan_from_json(text: str) -> Plan:
    try:
        return plan_from_dict(json.loads(text))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"That is not a valid RetireSim scenario file: {exc}") from exc
