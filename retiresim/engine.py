"""
engine.py

The core Monte Carlo simulation engine. It simulates many possible
futures ("paths") for a household's portfolio, year by year, and handles
all paths at once with numpy (no per-path Python loop), which is what
keeps 10,000+ paths fast enough for a responsive web page.

What one simulated year does, in order:

  1. Prices: the path's price level is updated with that year's inflation.
  2. Saving years: a contribution (today's dollars, optionally growing in
     real terms) plus any employer match is added to the portfolio, unless
     a saving pause applies. A one-time expense in a saving year is paid
     from the portfolio.
  3. Retirement years:
       a. the spending strategy sets desired spending, and any one-time
          expenses and fixed payments (such as a mortgage) are added;
       b. guaranteed income (Social Security, pensions) is received, net of
          income tax, and covers part of the spending;
       c. the rest is withdrawn from the portfolio, grossed up for the tax
          owed on the withdrawal, and limited to what the account holds;
          anything that cannot be funded is recorded as a shortfall;
       d. guaranteed income above spending is added to the portfolio.
  4. Growth: the portfolio earns the blend of stock and bond returns for
     the year (using the glide-path allocation), plus any return
     adjustment, less the annual fee.

A path whose balance reaches zero stays at zero for the rest of the run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from retiresim.return_models import SimulatedReturns
from retiresim.strategies import WithdrawalStrategy

DEPLETED_TOLERANCE = 1e-6


@dataclass(frozen=True)
class IncomeStream:
    """Guaranteed income such as Social Security or a pension."""
    name: str
    start_year: int            # simulation year (0 = today) the income begins
    annual_amount: float       # today's dollars
    inflation_adjusted: bool = True   # True: cost-of-living increases. False: fixed once it starts
    end_year: int | None = None       # last simulation year it is paid (None = for life)

    def __post_init__(self):
        if self.start_year < 0:
            raise ValueError("Income start_year cannot be negative.")
        if self.end_year is not None and self.end_year < self.start_year:
            raise ValueError("Income end_year cannot be before start_year.")
        if self.annual_amount < 0:
            raise ValueError("Income annual_amount cannot be negative.")


@dataclass(frozen=True)
class FixedPayment:
    """
    A payment that stays the same in nominal dollars, such as a mortgage.
    It is paid in simulation years start_year up to (not including) end_year,
    and, unlike spending, it does not rise with inflation.
    """
    name: str
    annual_amount: float
    start_year: int
    end_year: int

    def __post_init__(self):
        if self.annual_amount < 0:
            raise ValueError("Payment amount cannot be negative.")
        if self.start_year < 0 or self.end_year < self.start_year:
            raise ValueError("Payment years are not valid.")


@dataclass(frozen=True)
class LumpSum:
    """A one-time expense, such as a roof or a car, in today's dollars."""
    name: str
    year: int
    amount: float

    def __post_init__(self):
        if self.year < 0:
            raise ValueError("Lump sum year cannot be negative.")
        if self.amount < 0:
            raise ValueError("Lump sum amount cannot be negative.")


@dataclass(frozen=True)
class TaxProfile:
    """
    A simplified, effective-rate model of taxes.

    The portfolio is split across three kinds of account. Pre-tax money
    (traditional IRA or 401(k)) is taxed as ordinary income when withdrawn.
    Roth money is not taxed. Taxable money is taxed only on its gain, at
    the capital gains rate. Guaranteed income is taxed at `income_tax_rate`.
    All rates are average (effective) rates, not marginal brackets.
    """
    pretax_share: float = 0.0
    roth_share: float = 0.0
    taxable_share: float = 1.0
    pretax_rate: float = 0.0
    capital_gains_rate: float = 0.0
    taxable_gain_fraction: float = 0.5   # share of a taxable withdrawal that is gain
    income_tax_rate: float = 0.0

    def __post_init__(self):
        shares = (self.pretax_share, self.roth_share, self.taxable_share)
        if any(s < 0 for s in shares):
            raise ValueError("Account shares cannot be negative.")
        if abs(sum(shares) - 1.0) > 1e-6:
            raise ValueError("Account shares must add up to 100%.")
        for name in ("pretax_rate", "capital_gains_rate", "income_tax_rate"):
            if not 0.0 <= getattr(self, name) <= 0.6:
                raise ValueError(f"{name} must be between 0% and 60%.")
        if not 0.0 <= self.taxable_gain_fraction <= 1.0:
            raise ValueError("taxable_gain_fraction must be between 0 and 1.")

    @property
    def withdrawal_tax_rate(self) -> float:
        """Share of each gross portfolio withdrawal that is paid as tax."""
        return (self.pretax_share * self.pretax_rate
                + self.taxable_share * self.taxable_gain_fraction * self.capital_gains_rate)


@dataclass
class ScenarioConfig:
    """Everything the engine needs to know about the household's plan."""
    starting_balance: float
    stock_allocation: float          # 0.0 to 1.0; the rest is bonds
    n_years: int                     # total years simulated (saving + retirement)
    n_paths: int
    seed: int | None = None
    annual_fee: float = 0.0          # fund and advisory fees, as a share of assets
    glide_end_allocation: float | None = None   # stock share in the final year (linear glide)
    accumulation_years: int = 0      # saving years before withdrawals begin
    annual_contribution: float = 0.0     # today's dollars, saved each accumulation year
    contribution_growth: float = 0.0     # real yearly growth of the contribution
    annual_match: float = 0.0            # employer match, today's dollars, saved with the contribution
    pause_start: int = 0                 # first saving year with reduced saving
    pause_years: int = 0                 # how many saving years are reduced (0 = none)
    pause_keep: float = 0.0              # share of saving kept during the pause (0 = stop)
    income_streams: tuple = ()
    lump_sums: tuple = ()
    payments: tuple = ()
    taxes: TaxProfile = field(default_factory=TaxProfile)
    return_adjustment: float = 0.0   # added to every year's portfolio return (what-if haircut)

    def __post_init__(self):
        if self.starting_balance < 0:
            raise ValueError("starting_balance cannot be negative.")
        if not 0.0 <= self.stock_allocation <= 1.0:
            raise ValueError("stock_allocation must be between 0 and 1.")
        if self.glide_end_allocation is not None and not 0.0 <= self.glide_end_allocation <= 1.0:
            raise ValueError("glide_end_allocation must be between 0 and 1.")
        if self.n_years < 1:
            raise ValueError("n_years must be at least 1.")
        if self.n_paths < 1:
            raise ValueError("n_paths must be at least 1.")
        if not 0.0 <= self.annual_fee <= 0.10:
            raise ValueError("annual_fee must be between 0% and 10%.")
        if not 0 <= self.accumulation_years < self.n_years:
            raise ValueError("accumulation_years must leave at least one retirement year.")
        if self.annual_contribution < 0:
            raise ValueError("annual_contribution cannot be negative.")
        if self.annual_match < 0:
            raise ValueError("annual_match cannot be negative.")
        if self.pause_start < 0 or self.pause_years < 0:
            raise ValueError("The saving pause cannot start or last a negative number of years.")
        if not 0.0 <= self.pause_keep <= 1.0:
            raise ValueError("pause_keep must be between 0 and 1.")
        if not -0.2 <= self.return_adjustment <= 0.2:
            raise ValueError("return_adjustment must be between -20% and +20%.")
        object.__setattr__(self, "income_streams", tuple(self.income_streams))
        object.__setattr__(self, "lump_sums", tuple(self.lump_sums))
        object.__setattr__(self, "payments", tuple(self.payments))

    @property
    def retirement_years(self) -> int:
        return self.n_years - self.accumulation_years

    def saving_in_year(self, year: int) -> float:
        """Today's-dollar saving (own plus employer match) in a saving year."""
        if year >= self.accumulation_years:
            return 0.0
        amount = (self.annual_contribution + self.annual_match) * (1.0 + self.contribution_growth) ** year
        if self.pause_start <= year < self.pause_start + self.pause_years:
            amount *= self.pause_keep
        return amount

    def allocation_path(self) -> np.ndarray:
        """Stock share for each simulated year, shape (n_years,)."""
        if self.glide_end_allocation is None or self.n_years == 1:
            return np.full(self.n_years, self.stock_allocation)
        return np.linspace(self.stock_allocation, self.glide_end_allocation, self.n_years)


@dataclass
class SimulationResult:
    """
    Year-by-year history for every simulated path.

    balances has shape (n_paths, n_years + 1): column 0 is the starting
    balance and column i is the balance at the end of year i. The other
    arrays have shape (n_paths, n_years). All dollars are nominal unless a
    name says otherwise.
    """
    balances: np.ndarray
    withdrawals: np.ndarray            # gross amount taken from the portfolio
    cumulative_inflation: np.ndarray   # price level each year, versus today
    config: ScenarioConfig
    spending: np.ndarray | None = None       # spending actually funded
    income: np.ndarray | None = None         # guaranteed income received, after tax
    taxes: np.ndarray | None = None          # all tax paid (withdrawals and income)
    fees: np.ndarray | None = None           # fees charged by funds and advisors
    contributions: np.ndarray | None = None  # savings added
    shortfall: np.ndarray | None = None      # spending that could not be funded

    @property
    def real_balances(self) -> np.ndarray:
        """Balances in today's dollars, shape (n_paths, n_years + 1)."""
        real = np.empty_like(self.balances)
        real[:, 0] = self.balances[:, 0]
        real[:, 1:] = self.balances[:, 1:] / self.cumulative_inflation
        return real

    def real(self, nominal: np.ndarray) -> np.ndarray:
        """Converts any (n_paths, n_years) nominal array to today's dollars."""
        return nominal / self.cumulative_inflation


def _income_for_year(config: ScenarioConfig, year: int, factor: np.ndarray, locked: dict):
    """Gross guaranteed income in year `year`, shape (n_paths,)."""
    total = np.zeros_like(factor)
    for i, stream in enumerate(config.income_streams):
        if year < stream.start_year or (stream.end_year is not None and year >= stream.end_year):
            continue
        if stream.inflation_adjusted:
            total += stream.annual_amount * factor
        else:
            if i not in locked:
                locked[i] = factor.copy()   # purchasing power fixed when it starts
            total += stream.annual_amount * locked[i]
    return total


def run_simulation(
    config: ScenarioConfig,
    simulated_returns: SimulatedReturns,
    strategy: WithdrawalStrategy,
) -> SimulationResult:
    """Runs the simulation for every path at once (see the module docstring)."""
    n_paths, n_years = config.n_paths, config.n_years
    if simulated_returns.n_paths != n_paths or simulated_returns.n_years < n_years:
        raise ValueError(
            f"simulated returns have shape ({simulated_returns.n_paths}, "
            f"{simulated_returns.n_years}) but the scenario needs ({n_paths}, {n_years}).")

    strategy.reset(n_paths)
    allocation = config.allocation_path()
    tax_rate = config.taxes.withdrawal_tax_rate
    income_tax_rate = config.taxes.income_tax_rate

    balances = np.zeros((n_paths, n_years + 1))
    balances[:, 0] = config.starting_balance
    withdrawals = np.zeros((n_paths, n_years))
    cumulative = np.ones((n_paths, n_years))
    spending = np.zeros((n_paths, n_years))
    income = np.zeros((n_paths, n_years))
    taxes = np.zeros((n_paths, n_years))
    fees = np.zeros((n_paths, n_years))
    contributions = np.zeros((n_paths, n_years))
    shortfall = np.zeros((n_paths, n_years))

    factor = np.ones(n_paths)
    locked: dict = {}
    last_return = None

    for year in range(n_years):
        factor = factor * (1.0 + simulated_returns.inflation[:, year])
        cumulative[:, year] = factor
        balance = balances[:, year]
        saved = np.zeros(n_paths)
        gross = np.zeros(n_paths)

        if year < config.accumulation_years:
            saved = config.saving_in_year(year) * factor
            contributions[:, year] = saved
            expense = sum((ls.amount for ls in config.lump_sums if ls.year == year), 0.0)
            saved = saved - expense * factor      # a sudden expense in a saving year
        else:
            retirement_year = year - config.accumulation_years
            wanted = strategy.withdrawal_for_year(
                retirement_year, balance, factor, last_portfolio_return=last_return)
            lump = sum((ls.amount for ls in config.lump_sums if ls.year == year), 0.0)
            owed = sum((p.annual_amount for p in config.payments
                        if p.start_year <= year < p.end_year), 0.0)
            need = wanted + lump * factor + owed

            income_gross = _income_for_year(config, year, factor, locked)
            income_tax = income_gross * income_tax_rate
            income_net = income_gross - income_tax

            gap = np.maximum(need - income_net, 0.0)
            surplus = np.maximum(income_net - need, 0.0)

            gross = np.minimum(gap / (1.0 - tax_rate), np.maximum(balance, 0.0))
            net_from_portfolio = gross * (1.0 - tax_rate)

            withdrawals[:, year] = gross
            income[:, year] = income_net
            taxes[:, year] = (gross - net_from_portfolio) + income_tax
            shortfall[:, year] = gap - net_from_portfolio
            spending[:, year] = np.minimum(need, income_net + net_from_portfolio)
            saved = surplus   # unspent guaranteed income is reinvested

        after = balance - gross + saved

        blended = (allocation[year] * simulated_returns.stock_returns[:, year]
                   + (1.0 - allocation[year]) * simulated_returns.bond_returns[:, year]
                   + config.return_adjustment)
        net_return = blended - config.annual_fee
        fees[:, year] = np.maximum(after, 0.0) * config.annual_fee
        balances[:, year + 1] = np.maximum(after * (1.0 + net_return), 0.0)
        last_return = net_return

    return SimulationResult(
        balances=balances, withdrawals=withdrawals, cumulative_inflation=cumulative,
        config=config, spending=spending, income=income, taxes=taxes, fees=fees,
        contributions=contributions, shortfall=shortfall)
