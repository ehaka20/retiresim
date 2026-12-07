"""
sweep.py

Answers "how much can I safely withdraw?" in two ways:

  - sweep_withdrawals: runs the same simulated market paths with a range of
    first-year withdrawal amounts and reports the success probability of
    each.
  - max_sustainable_withdrawal: uses bisection to find the largest
    first-year withdrawal that still meets a target success probability.

Both reuse ONE set of simulated returns for every withdrawal amount
(sometimes called "common random numbers"). That way the only thing that
changes between runs is the withdrawal, so the success probability can
only go down as the withdrawal goes up. If each run drew fresh random
returns, sampling noise could make a bigger withdrawal look safer than a
smaller one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from retiresim.engine import ScenarioConfig, run_simulation
from retiresim.return_models import SimulatedReturns
from retiresim.statistics import compute_summary
from retiresim.strategies import FixedRealWithdrawal


@dataclass
class SweepPoint:
    annual_withdrawal: float     # first-year dollar amount (inflation-adjusted after)
    success_probability: float   # 0.0 to 1.0


def _success_probability(
    config: ScenarioConfig,
    sim_returns: SimulatedReturns,
    annual_withdrawal: float,
) -> float:
    strategy = FixedRealWithdrawal(annual_amount=annual_withdrawal)
    result = run_simulation(config, sim_returns, strategy)
    return compute_summary(result).success_probability


def sweep_withdrawals(
    config: ScenarioConfig,
    sim_returns: SimulatedReturns,
    amounts: Sequence[float],
) -> list[SweepPoint]:
    """Success probability for each first-year withdrawal amount in `amounts`."""
    if len(amounts) == 0:
        raise ValueError("amounts must contain at least one withdrawal amount.")
    if any(a < 0 for a in amounts):
        raise ValueError("withdrawal amounts cannot be negative.")

    return [
        SweepPoint(float(a), _success_probability(config, sim_returns, float(a)))
        for a in amounts
    ]


def max_sustainable_withdrawal(
    config: ScenarioConfig,
    sim_returns: SimulatedReturns,
    target_success: float = 0.90,
    tolerance: float = 50.0,
    max_iterations: int = 60,
) -> float:
    """
    Largest first-year withdrawal (to within `tolerance` dollars) whose
    success probability is at least `target_success`.

    Bisection works because success probability never increases as the
    withdrawal grows (with the returns held fixed). We keep `low` as an
    amount known to meet the target and `high` as one known to miss it,
    then repeatedly test the midpoint.
    """
    if not 0.0 < target_success <= 1.0:
        raise ValueError("target_success must be greater than 0 and at most 1.")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")

    if config.starting_balance == 0:
        return 0.0

    low = 0.0
    high = float(config.starting_balance)  # withdrawing everything in year 1

    if _success_probability(config, sim_returns, low) < target_success:
        return 0.0  # even withdrawing nothing can't reach the target
    if _success_probability(config, sim_returns, high) >= target_success:
        return high  # only possible in odd edge cases such as deflation

    for _ in range(max_iterations):
        if high - low <= tolerance:
            break
        mid = (low + high) / 2.0
        if _success_probability(config, sim_returns, mid) >= target_success:
            low = mid
        else:
            high = mid

    return low
