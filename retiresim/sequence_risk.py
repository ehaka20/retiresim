"""
sequence_risk.py

Sequence-of-returns risk: two retirees can earn the same AVERAGE return
over 30 years and end up in very different places, because bad returns in
the first few years hurt far more when withdrawals are also happening.

This module tests that idea on the simulation results. It ranks every
simulated path by how well the portfolio did in the first few years, splits
the paths into equal-sized groups (worst start to best start), and reports
each group's success probability and median ending balance. If sequence
risk is real, the worst-start group should fail far more often.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retiresim.engine import SimulationResult
from retiresim.return_models import SimulatedReturns
from retiresim.statistics import success_mask


@dataclass
class SequenceGroup:
    label: str
    n_paths: int
    avg_early_return: float        # average cumulative return over the early years
    success_probability: float     # 0.0 to 1.0
    median_ending_balance: float


def early_cumulative_return(
    stock_allocation: float,
    sim_returns: SimulatedReturns,
    n_early_years: int,
) -> np.ndarray:
    """
    Cumulative blended (stock/bond) return over the first `n_early_years`
    for every path, as a decimal (0.10 = +10%). Shape: (n_paths,).
    Withdrawals are ignored here on purpose: this measures the market
    sequence itself, not what the retiree did.
    """
    blended = (
        stock_allocation * sim_returns.stock_returns[:, :n_early_years]
        + (1.0 - stock_allocation) * sim_returns.bond_returns[:, :n_early_years]
    )
    return np.prod(1.0 + blended, axis=1) - 1.0


def _group_label(index: int, n_groups: int) -> str:
    lo = round(100 * index / n_groups)
    hi = round(100 * (index + 1) / n_groups)
    label = f"{lo}th–{hi}th percentile"
    if index == 0:
        label += " (worst start)"
    elif index == n_groups - 1:
        label += " (best start)"
    return label


def sequence_risk_analysis(
    result: SimulationResult,
    sim_returns: SimulatedReturns,
    n_early_years: int = 5,
    n_groups: int = 4,
) -> list[SequenceGroup]:
    """Groups paths by early-year performance, worst first."""
    config = result.config
    if not 1 <= n_early_years <= config.n_years:
        raise ValueError("n_early_years must be between 1 and the number of simulated years.")
    if not 2 <= n_groups <= config.n_paths:
        raise ValueError("n_groups must be at least 2 and at most the number of paths.")

    early = early_cumulative_return(config.stock_allocation, sim_returns, n_early_years)
    ok = success_mask(result)
    ending = result.balances[:, -1]

    order = np.argsort(early)  # ascending: worst early returns first
    groups = []
    for i, idx in enumerate(np.array_split(order, n_groups)):
        groups.append(SequenceGroup(
            label=_group_label(i, n_groups),
            n_paths=int(len(idx)),
            avg_early_return=float(np.mean(early[idx])),
            success_probability=float(np.mean(ok[idx])),
            median_ending_balance=float(np.median(ending[idx])),
        ))
    return groups
