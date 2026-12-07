"""
strategies.py

A spending strategy answers one question each retirement year: how much do
we want to spend? Strategies work on numpy arrays of shape (n_paths,) so
the engine can apply them to every simulated path at once.

All amounts are nominal dollars for that year. Amounts a user types in are
"today's dollars" and are scaled by the path's cumulative inflation.

Four strategies are provided:

  FixedRealWithdrawal      a fixed amount that keeps its purchasing power
  PercentOfBalanceWithdrawal   a fixed percentage of the current balance
  GuardrailsWithdrawal     Guyton-Klinger decision rules (simplified)
  DynamicSpendingWithdrawal    percentage of balance with a ceiling and floor
                           on year-to-year changes (Vanguard-style)

The engine calls reset() before each simulation so strategies that
remember last year's spending start clean.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_EPS = 1e-9


class WithdrawalStrategy:
    """Base class. Subclasses implement withdrawal_for_year."""

    name = "base"

    def reset(self, n_paths: int) -> None:
        """Called once before a simulation. Stateless strategies ignore it."""

    def withdrawal_for_year(
        self,
        year_index: int,
        balances: np.ndarray,
        cumulative_inflation: np.ndarray,
        last_portfolio_return: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Desired spending for each path this year (before other income,
        taxes, or the limit of what is left in the account).

        year_index: 0-based RETIREMENT year (0 is the first year of
            withdrawals, even if saving came first).
        balances: portfolio balance at the start of the year, (n_paths,).
        cumulative_inflation: price level versus today, 1.08 meaning 8%
            higher, (n_paths,).
        last_portfolio_return: last year's portfolio return per path, or
            None in the first year.
        """
        raise NotImplementedError


@dataclass
class FixedRealWithdrawal(WithdrawalStrategy):
    """
    Spends a fixed amount in today's dollars, adjusted for inflation every
    year. This is the classic "4% rule" style of withdrawal.
    """
    annual_amount: float
    name: str = "fixed_real"

    def withdrawal_for_year(self, year_index, balances, cumulative_inflation,
                            last_portfolio_return=None):
        return self.annual_amount * cumulative_inflation


@dataclass
class PercentOfBalanceWithdrawal(WithdrawalStrategy):
    """
    Spends a fixed percentage of the current balance each year. Spending
    rises and falls with the portfolio, and the account can never be fully
    used up, so "success" for this strategy is better judged by spending
    levels than by running out.
    """
    percent: float  # 0.04 means 4%
    name: str = "percent_of_balance"

    def withdrawal_for_year(self, year_index, balances, cumulative_inflation,
                            last_portfolio_return=None):
        return self.percent * np.maximum(balances, 0.0)


@dataclass
class GuardrailsWithdrawal(WithdrawalStrategy):
    """
    Simplified Guyton-Klinger decision rules.

    Year 1 spends `initial_amount` (today's dollars). Each later year:
      1. Inflation rule: last year's spending rises with inflation, except
         after a losing year when the withdrawal rate is above where it
         started (then spending is held flat).
      2. Capital preservation: if the withdrawal rate has climbed more than
         `upper_band` above the starting rate, spending is cut by `step`.
      3. Prosperity: if the rate has fallen more than `lower_band` below
         the starting rate, spending is raised by `step`.
    """
    initial_amount: float
    upper_band: float = 0.20
    lower_band: float = 0.20
    step: float = 0.10
    name: str = "guardrails"
    _prev_spend: np.ndarray | None = field(default=None, repr=False, init=False)
    _prev_cum: np.ndarray | None = field(default=None, repr=False, init=False)
    _initial_rate: np.ndarray | None = field(default=None, repr=False, init=False)

    def reset(self, n_paths: int) -> None:
        self._prev_spend = None
        self._prev_cum = None
        self._initial_rate = None

    def withdrawal_for_year(self, year_index, balances, cumulative_inflation,
                            last_portfolio_return=None):
        bal = np.maximum(balances, _EPS)
        if year_index == 0 or self._prev_spend is None:
            spend = self.initial_amount * cumulative_inflation
            self._initial_rate = spend / bal
        else:
            inflated = self._prev_spend * (cumulative_inflation / self._prev_cum)
            hold = np.zeros(len(bal), dtype=bool)
            if last_portfolio_return is not None:
                hold = (last_portfolio_return < 0) & (self._prev_spend / bal > self._initial_rate)
            spend = np.where(hold, self._prev_spend, inflated)
            rate = spend / bal
            spend = np.where(rate > self._initial_rate * (1 + self.upper_band),
                             spend * (1 - self.step),
                             np.where(rate < self._initial_rate * (1 - self.lower_band),
                                      spend * (1 + self.step), spend))
        self._prev_spend = spend
        self._prev_cum = np.array(cumulative_inflation, copy=True)
        return spend


@dataclass
class DynamicSpendingWithdrawal(WithdrawalStrategy):
    """
    Spends a percentage of the current balance, but limits how much real
    (inflation-adjusted) spending may change from one year to the next:
    it can rise by at most `ceiling` and fall by at most `floor`. This
    gives a steadier paycheck than a pure percentage rule while still
    responding to the market. Year 1 spends `initial_amount`.
    """
    initial_amount: float
    percent: float = 0.05
    ceiling: float = 0.05
    floor: float = 0.025
    name: str = "dynamic"
    _prev_real: np.ndarray | None = field(default=None, repr=False, init=False)

    def reset(self, n_paths: int) -> None:
        self._prev_real = None

    def withdrawal_for_year(self, year_index, balances, cumulative_inflation,
                            last_portfolio_return=None):
        if year_index == 0 or self._prev_real is None:
            real = np.full(len(balances), self.initial_amount, dtype=float)
        else:
            target = self.percent * np.maximum(balances, 0.0) / cumulative_inflation
            real = np.clip(target,
                           self._prev_real * (1 - self.floor),
                           self._prev_real * (1 + self.ceiling))
        self._prev_real = real
        return real * cumulative_inflation


STRATEGY_NAMES = ("fixed_real", "percent_of_balance", "guardrails", "dynamic")


def get_strategy(name: str, **kwargs) -> WithdrawalStrategy:
    """Factory so the UI and config files can pick a strategy by name."""
    try:
        if name == "fixed_real":
            return FixedRealWithdrawal(annual_amount=kwargs["annual_amount"])
        if name == "percent_of_balance":
            return PercentOfBalanceWithdrawal(percent=kwargs["percent"])
        if name == "guardrails":
            return GuardrailsWithdrawal(
                initial_amount=kwargs["annual_amount"],
                upper_band=kwargs.get("upper_band", 0.20),
                lower_band=kwargs.get("lower_band", 0.20),
                step=kwargs.get("step", 0.10))
        if name == "dynamic":
            return DynamicSpendingWithdrawal(
                initial_amount=kwargs["annual_amount"],
                percent=kwargs.get("percent", 0.05),
                ceiling=kwargs.get("ceiling", 0.05),
                floor=kwargs.get("floor", 0.025))
    except KeyError as exc:
        raise ValueError(f"Strategy '{name}' needs the parameter {exc.args[0]}.") from exc
    raise ValueError(f"Unknown withdrawal strategy '{name}'. Choose from: {list(STRATEGY_NAMES)}")
