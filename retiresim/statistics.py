"""
statistics.py

Turns the raw year-by-year balances from the simulation engine into the
summary numbers the user actually cares about: probability of success,
percentile outcomes, and drawdown.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retiresim.engine import SimulationResult

DEPLETED_TOLERANCE = 1e-6
DEFAULT_PERCENTILES = (10, 25, 50, 75, 90)


@dataclass
class SummaryStats:
    success_probability: float          # fraction of paths that never hit zero
    ending_percentiles: dict[int, float]  # percentile -> ending balance
    median_depletion_year: float | None  # None if no paths failed
    average_max_drawdown: float          # average of each path's worst peak-to-trough drop
    worst_max_drawdown: float
    n_paths: int
    n_failed: int


def _max_drawdown_per_path(balances: np.ndarray) -> np.ndarray:
    """
    balances: shape (n_paths, n_years + 1).
    Returns, for each path, the largest percentage drop from a running
    peak balance to any later point (0.0 if the balance never dropped).
    """
    running_peak = np.maximum.accumulate(balances, axis=1)
    # Avoid divide-by-zero where the peak is 0 (only happens if starting
    # balance is 0, an edge case); treat drawdown as 0 there.
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = np.where(running_peak > 0, (running_peak - balances) / running_peak, 0.0)
    return np.max(drawdown, axis=1)


def _depletion_year_per_path(balances: np.ndarray, first_year: int = 0) -> np.ndarray:
    """
    balances: shape (n_paths, n_years + 1).
    Returns the first year index (1-based) each path hits ~0, or -1 if it
    never does. Only years from `first_year` on count, so a person who
    starts with nothing, or pays a big bill, while still saving has not
    "run out" of retirement money.
    """
    depleted = balances <= DEPLETED_TOLERANCE
    depleted[:, :first_year] = False
    # argmax returns the first True; if a row is all False, argmax gives 0,
    # so we separately check whether depletion ever actually happened.
    first_depleted_idx = np.argmax(depleted, axis=1)
    ever_depleted = depleted.any(axis=1)
    result = np.where(ever_depleted, first_depleted_idx, -1)
    return result


def success_mask(result: SimulationResult) -> np.ndarray:
    """
    Boolean array of shape (n_paths,): True for every path whose balance
    never hit zero. This is the per-path version of the success
    probability, used when paths need to be grouped (sequence-of-returns
    analysis).
    """
    return _depletion_year_per_path(result.balances, result.config.accumulation_years) < 0


def compute_summary(
    result: SimulationResult,
    percentiles: tuple[int, ...] = DEFAULT_PERCENTILES,
) -> SummaryStats:
    balances = result.balances
    n_paths = balances.shape[0]

    ending_balances = balances[:, -1]
    depletion_year = _depletion_year_per_path(balances, result.config.accumulation_years)
    failed_mask = depletion_year >= 0
    n_failed = int(np.sum(failed_mask))

    success_probability = float(1.0 - n_failed / n_paths)

    ending_percentiles = {
        p: float(np.percentile(ending_balances, p)) for p in percentiles
    }

    median_depletion_year = (
        float(np.median(depletion_year[failed_mask])) if n_failed > 0 else None
    )

    drawdowns = _max_drawdown_per_path(balances)

    return SummaryStats(
        success_probability=success_probability,
        ending_percentiles=ending_percentiles,
        median_depletion_year=median_depletion_year,
        average_max_drawdown=float(np.mean(drawdowns)),
        worst_max_drawdown=float(np.max(drawdowns)),
        n_paths=n_paths,
        n_failed=n_failed,
    )


def percentile_balance_over_time(
    result: SimulationResult,
    percentiles: tuple[int, ...] = DEFAULT_PERCENTILES,
) -> dict[int, np.ndarray]:
    """
    Returns, for each requested percentile, an array of length n_years + 1
    giving that percentile's balance at every point in time. This is what
    draws the bands of the fan chart.
    """
    return {p: np.percentile(result.balances, p, axis=0) for p in percentiles}


# ---------------------------------------------------------------------------
# Extended analysis: confidence intervals, real dollars, shortfall, legacy
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (Wilson, 1927)."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


@dataclass
class ExtendedStats:
    success_probability: float
    success_interval: tuple[float, float]
    ending_real_percentiles: dict[int, float]    # today's dollars
    ending_nominal_percentiles: dict[int, float]
    median_depletion_year: float | None
    expected_shortfall_real: float     # average unfunded spending (today's $), failed paths only
    legacy_probability: float          # share of paths ending with at least the legacy target
    average_real_spending: float
    total_taxes_real: float            # average lifetime tax paid, today's dollars
    total_fees_real: float
    n_paths: int
    n_failed: int
    average_max_drawdown: float = 0.0   # average of each path's worst peak-to-trough drop
    worst_max_drawdown: float = 0.0


def depletion_curve(result: SimulationResult) -> np.ndarray:
    """Share of paths that have run out by each year, length n_years + 1."""
    depleted = result.balances <= DEPLETED_TOLERANCE
    depleted[:, :result.config.accumulation_years] = False
    return np.maximum.accumulate(depleted, axis=1).mean(axis=0)


def compute_extended(result: SimulationResult, legacy_target_real: float = 0.0,
                     percentiles: tuple[int, ...] = DEFAULT_PERCENTILES) -> ExtendedStats:
    base = compute_summary(result, percentiles)
    real_end = result.real_balances[:, -1]
    failed = _depletion_year_per_path(result.balances, result.config.accumulation_years) >= 0
    zeros = np.zeros_like(result.withdrawals)

    def real_total(arr):
        return float(np.mean(np.sum(result.real(arr if arr is not None else zeros), axis=1)))

    short_real = result.real(result.shortfall) if result.shortfall is not None else zeros
    short_total = np.sum(short_real, axis=1)
    expected_short = float(np.mean(short_total[failed])) if failed.any() else 0.0
    spend = result.spending if result.spending is not None else result.withdrawals
    retire_years = result.config.retirement_years
    avg_spend = float(np.mean(np.sum(result.real(spend), axis=1)) / retire_years)
    return ExtendedStats(
        success_probability=base.success_probability,
        success_interval=wilson_interval(base.n_paths - base.n_failed, base.n_paths),
        ending_real_percentiles={p: float(np.percentile(real_end, p)) for p in percentiles},
        ending_nominal_percentiles=base.ending_percentiles,
        median_depletion_year=base.median_depletion_year,
        expected_shortfall_real=expected_short,
        legacy_probability=float(np.mean(real_end >= legacy_target_real)) if legacy_target_real > 0
        else base.success_probability,
        average_real_spending=avg_spend,
        total_taxes_real=real_total(result.taxes),
        total_fees_real=real_total(result.fees),
        n_paths=base.n_paths, n_failed=base.n_failed,
        average_max_drawdown=base.average_max_drawdown,
        worst_max_drawdown=base.worst_max_drawdown)


def percentile_real_balance_over_time(result: SimulationResult,
                                      percentiles: tuple[int, ...] = DEFAULT_PERCENTILES):
    """Like percentile_balance_over_time but in today's dollars."""
    real = result.real_balances
    return {p: np.percentile(real, p, axis=0) for p in percentiles}


def percentile_spending_over_time(result: SimulationResult,
                                  percentiles: tuple[int, ...] = (10, 50, 90)):
    """Real spending percentiles per year, shape (n_years,) each."""
    spend = result.spending if result.spending is not None else result.withdrawals
    real = result.real(spend)
    return {p: np.percentile(real, p, axis=0) for p in percentiles}
