"""
analysis.py

Higher-level questions built on top of run_plan:

  max_sustainable_spending   the most you can spend and still hit a target
                             success probability (bisection search)
  sensitivity                which assumptions move the answer the most
                             (tornado chart data)
  allocation_frontier        success probability across stock allocations
  compare_strategies         the same market futures run under each strategy
  spending_sweep             success probability across spending levels

All of these reuse one draw of random returns, so differences between
results come from the change being tested rather than from luck.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retiresim.data_loader import HistoricalReturns
from retiresim.scenario import Plan, run_plan, simulate_returns
from retiresim.statistics import compute_extended, success_mask


def _success(plan: Plan, history, returns) -> float:
    return float(success_mask(run_plan(plan, history, returns)).mean())


def spending_sweep(plan: Plan, history: HistoricalReturns, amounts) -> np.ndarray:
    """Success probability for each annual spending amount."""
    returns = simulate_returns(plan, history)
    return np.array([_success(plan.with_(annual_spending=float(a)), history, returns)
                     for a in amounts])


def max_sustainable_spending(plan: Plan, history: HistoricalReturns,
                             target: float = 0.90, tolerance: float = 100.0) -> float:
    """Largest first-year spending (today's $) whose success probability >= target."""
    returns = simulate_returns(plan, history)
    lo, hi = 0.0, max(plan.starting_balance, plan.annual_spending * 4, 1.0)
    if _success(plan.with_(annual_spending=hi), history, returns) >= target:
        return hi
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        if _success(plan.with_(annual_spending=mid), history, returns) >= target:
            lo = mid
        else:
            hi = mid
    return lo


def allocation_frontier(plan: Plan, history: HistoricalReturns, allocations=None):
    allocations = np.linspace(0, 1, 11) if allocations is None else np.asarray(allocations)
    returns = simulate_returns(plan, history)
    probs = np.array([_success(plan.with_(stock_allocation=float(a), glide_end_allocation=None),
                               history, returns) for a in allocations])
    return allocations, probs


@dataclass
class SensitivityRow:
    label: str
    low_label: str
    high_label: str
    low_success: float
    high_success: float
    base_success: float

    @property
    def swing(self) -> float:
        return abs(self.high_success - self.low_success)


def sensitivity(plan: Plan, history: HistoricalReturns) -> list[SensitivityRow]:
    """One-at-a-time changes to key inputs, sorted by how much they matter."""
    returns = simulate_returns(plan, history)
    base = _success(plan, history, returns)
    tests = [
        ("Spending", "-20%", "+20%",
         plan.with_(annual_spending=plan.annual_spending * 0.8),
         plan.with_(annual_spending=plan.annual_spending * 1.2)),
        ("Stock allocation", "-20 pts", "+20 pts",
         plan.with_(stock_allocation=max(0.0, plan.stock_allocation - 0.2), glide_end_allocation=None),
         plan.with_(stock_allocation=min(1.0, plan.stock_allocation + 0.2), glide_end_allocation=None)),
        ("Market returns", "-1 pt/yr", "+1 pt/yr",
         plan.with_(return_adjustment=plan.return_adjustment - 0.01),
         plan.with_(return_adjustment=plan.return_adjustment + 0.01)),
        ("Fees", "+1 pt", "0",
         plan.with_(annual_fee=min(0.10, plan.annual_fee + 0.01)),
         plan.with_(annual_fee=0.0)),
        ("Starting balance", "-20%", "+20%",
         plan.with_(starting_balance=plan.starting_balance * 0.8),
         plan.with_(starting_balance=plan.starting_balance * 1.2)),
        ("Time horizon", "+5 yrs", "-5 yrs",
         plan.with_(n_years=plan.n_years + 5),
         plan.with_(n_years=max(plan.accumulation_years + 1, plan.n_years - 5))),
    ]
    rows = []
    for label, lo_l, hi_l, lo_p, hi_p in tests:
        # a longer horizon needs more simulated years than the base draw has
        lo_ret = returns if lo_p.n_years <= plan.n_years else simulate_returns(lo_p, history)
        rows.append(SensitivityRow(label, lo_l, hi_l,
                                   _success(lo_p, history, lo_ret),
                                   _success(hi_p, history, returns), base))
    return sorted(rows, key=lambda r: r.swing, reverse=True)


def compare_strategies(plan: Plan, history: HistoricalReturns, strategies=None):
    """Runs one set of market futures under each spending strategy."""
    names = strategies or ("fixed_real", "guardrails", "dynamic", "percent_of_balance")
    returns = simulate_returns(plan, history)
    out = {}
    for name in names:
        variant = plan.with_(strategy=name, strategy_params=())
        res = run_plan(variant, history, returns)
        out[name] = (res, compute_extended(res, plan.legacy_target))
    return out
