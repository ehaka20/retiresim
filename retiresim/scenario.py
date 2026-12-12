"""
scenario.py

A Plan is the complete, user-facing description of a retirement scenario
(everything the sidebar form collects). run_plan() turns a Plan into
simulated returns, a ScenarioConfig and a SimulationResult. Everything else
in the app (sweeps, sensitivity, comparisons) is built by changing a Plan
with dataclasses.replace and running it again with the SAME random seed,
so differences between runs come from the change, not from luck
(common random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from retiresim.data_loader import HistoricalReturns
from retiresim.engine import (IncomeStream, LumpSum, ScenarioConfig, SimulationResult,
                              TaxProfile, run_simulation)
from retiresim.return_models import MarketAssumptions, SimulatedReturns, get_model
from retiresim.strategies import get_strategy


@dataclass(frozen=True)
class Plan:
    starting_balance: float = 1_000_000
    annual_spending: float = 40_000        # today's dollars, first retirement year
    n_years: int = 30                      # total years (saving + retirement)
    accumulation_years: int = 0
    annual_contribution: float = 0.0
    contribution_growth: float = 0.0
    annual_match: float = 0.0              # employer match, today's dollars
    pause_start: int = 0
    pause_years: int = 0
    pause_keep: float = 0.0
    stock_allocation: float = 0.60
    glide_end_allocation: float | None = None
    annual_fee: float = 0.005
    strategy: str = "fixed_real"
    strategy_params: tuple = ()            # ((name, value), ...) hashable for caching
    model: str = "historical_bootstrap"
    model_params: tuple = ()
    n_paths: int = 5_000
    seed: int = 42
    income_streams: tuple = ()
    lump_sums: tuple = ()
    payments: tuple = ()
    taxes: TaxProfile = field(default_factory=TaxProfile)
    return_adjustment: float = 0.0
    legacy_target: float = 0.0             # today's dollars
    stress: tuple = ()                     # names from STRESS_TESTS, e.g. ("crash",)

    def with_(self, **changes) -> "Plan":
        return replace(self, **changes)

    @property
    def retirement_years(self) -> int:
        return self.n_years - self.accumulation_years

    @property
    def initial_withdrawal_rate(self) -> float:
        return self.annual_spending / self.starting_balance if self.starting_balance else float("inf")

    def to_config(self) -> ScenarioConfig:
        return ScenarioConfig(
            starting_balance=self.starting_balance, stock_allocation=self.stock_allocation,
            n_years=self.n_years, n_paths=self.n_paths, seed=self.seed,
            annual_fee=self.annual_fee, glide_end_allocation=self.glide_end_allocation,
            accumulation_years=self.accumulation_years,
            annual_contribution=self.annual_contribution,
            contribution_growth=self.contribution_growth, annual_match=self.annual_match,
            pause_start=self.pause_start, pause_years=self.pause_years, pause_keep=self.pause_keep,
            income_streams=self.income_streams, lump_sums=self.lump_sums,
            payments=self.payments,
            taxes=self.taxes, return_adjustment=self.return_adjustment)

    def make_strategy(self):
        params = dict(self.strategy_params)
        params.setdefault("annual_amount", self.annual_spending)
        params.setdefault("percent", self.initial_withdrawal_rate)
        return get_strategy(self.strategy, **params)

    def make_model(self, history: HistoricalReturns):
        params = dict(self.model_params)
        if self.model == "assumptions" and "assumptions" not in params:
            params["assumptions"] = MarketAssumptions.from_history(history)
        return get_model(self.model, history, **params)


STRESS_TESTS = {
    "crash": "Early crash: stocks fall 35% in the first two years of retirement",
    "stagflation": "Stagflation: 6.5% inflation for three years while stocks earn no real return",
}
CRASH_DROP = 0.35
STAGFLATION_RATE = 0.065


def apply_stress(sr: SimulatedReturns, plan: Plan) -> SimulatedReturns:
    """Overwrites a few years of the random draw with a chosen bad stretch.

    Both stretches start the year retirement begins, which is when a bad
    stretch does the most damage (sequence risk). Every path gets the same
    shock; the rest of each path stays random.
    """
    if not plan.stress:
        return sr
    stock, bond, infl = sr.stock_returns.copy(), sr.bond_returns.copy(), sr.inflation.copy()
    start = min(plan.accumulation_years, sr.n_years - 1)
    if "crash" in plan.stress:
        per_year = (1.0 - CRASH_DROP) ** 0.5 - 1.0          # two years that add up to -35%
        stock[:, start:start + 2] = per_year
    if "stagflation" in plan.stress:
        window = slice(start, start + 3)
        real = (1.0 + stock[:, window]) / (1.0 + infl[:, window]) - 1.0
        infl[:, window] = STAGFLATION_RATE
        stock[:, window] = (1.0 + np.minimum(real, 0.0)) * (1.0 + STAGFLATION_RATE) - 1.0
    return SimulatedReturns(stock, bond, infl)


def simulate_returns(plan: Plan, history: HistoricalReturns) -> SimulatedReturns:
    """Draws the random returns for a plan (depends only on model, seed, size)."""
    rng = np.random.default_rng(plan.seed)
    return apply_stress(plan.make_model(history).simulate(plan.n_paths, plan.n_years, rng), plan)


def run_plan(plan: Plan, history: HistoricalReturns,
             returns: SimulatedReturns | None = None) -> SimulationResult:
    """Runs a plan. Pass `returns` to reuse an earlier draw (common random numbers)."""
    sr = returns if returns is not None else simulate_returns(plan, history)
    return run_simulation(plan.to_config(), sr, plan.make_strategy())


def plan_problems(plan: Plan) -> list[str]:
    """Friendly, human-readable warnings about a plan (not errors)."""
    notes = []
    if plan.starting_balance > 0 and plan.retirement_years > 0:
        rate = plan.initial_withdrawal_rate
        if rate > 0.07:
            notes.append(f"A first-year withdrawal rate of {rate:.1%} is very high; "
                         "most historical research suggests about 3% to 4.5% for 30 years.")
    if plan.model == "historical_bootstrap" and plan.retirement_years > 40:
        notes.append("Horizons beyond 40 years stretch what the historical record can support.")
    if plan.strategy == "percent_of_balance":
        notes.append("Percent-of-balance never runs out, so judge it by spending, not by success.")
    return notes
