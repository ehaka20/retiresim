"""
finance.py

Everyday money math that the web page does for the user: mortgage
payments and payoff, how much to save to reach a goal, how big a nest egg
a spending level needs, and a monthly budget total. These are plain
formulas (no randomness), so they are exact and easy to check by hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np

BUDGET_CATEGORIES = (
    "Housing (rent, taxes, insurance, upkeep)", "Utilities and phone", "Food and groceries",
    "Transportation", "Health care and insurance", "Travel and fun", "Gifts and family",
    "Everything else",
)


@dataclass(frozen=True)
class Mortgage:
    balance: float          # what is owed today
    annual_rate: float      # 0.065 means 6.5%
    years_left: float       # years until the last payment

    def __post_init__(self):
        if self.balance < 0:
            raise ValueError("Mortgage balance cannot be negative.")
        if not 0.0 <= self.annual_rate <= 0.30:
            raise ValueError("Mortgage rate must be between 0% and 30%.")
        if self.years_left < 0 or self.years_left > 50:
            raise ValueError("Mortgage years left must be between 0 and 50.")

    @property
    def n_months(self) -> int:
        return int(round(self.years_left * 12))

    @property
    def monthly_payment(self) -> float:
        """Principal-and-interest payment that pays the loan off exactly."""
        n = self.n_months
        if n == 0 or self.balance == 0:
            return 0.0
        r = self.annual_rate / 12
        if r == 0:
            return self.balance / n
        return self.balance * r / (1 - (1 + r) ** -n)

    @property
    def annual_payment(self) -> float:
        return self.monthly_payment * 12

    @property
    def total_interest(self) -> float:
        return max(self.monthly_payment * self.n_months - self.balance, 0.0)

    @property
    def payoff_years(self) -> int:
        """Whole simulation years in which at least one payment is made."""
        return int(ceil(self.n_months / 12))

    def yearly_balances(self) -> np.ndarray:
        """Balance owed at the end of each year, starting with today (length years + 1)."""
        r = self.annual_rate / 12
        pay = self.monthly_payment
        bal = self.balance
        out = [bal]
        for month in range(1, self.n_months + 1):
            bal = max(bal * (1 + r) - pay, 0.0)
            if month % 12 == 0 or month == self.n_months:
                out.append(bal)
        return np.array(out)

    def yearly_interest_and_principal(self):
        """Interest paid and principal paid in each year, two arrays."""
        r = self.annual_rate / 12
        pay = self.monthly_payment
        bal = self.balance
        interest, principal = [], []
        i_acc = p_acc = 0.0
        for month in range(1, self.n_months + 1):
            i = bal * r
            p = min(pay - i, bal)
            bal -= p
            i_acc += i
            p_acc += p
            if month % 12 == 0 or month == self.n_months:
                interest.append(i_acc)
                principal.append(p_acc)
                i_acc = p_acc = 0.0
        return np.array(interest), np.array(principal)


def balance_after_extra_payments(m: Mortgage, extra_monthly: float):
    """Months to pay off and total interest if an extra amount is paid every month."""
    r = m.annual_rate / 12
    pay = m.monthly_payment + extra_monthly
    bal, months, interest = m.balance, 0, 0.0
    while bal > 0.005 and months < 1200:
        i = bal * r
        interest += i
        bal = bal + i - pay
        months += 1
    return months, interest


def retirement_number(annual_spending: float, annual_income: float = 0.0,
                      withdrawal_rate: float = 0.04) -> float:
    """Portfolio needed so the withdrawal rate covers spending not met by other income."""
    if not 0.005 <= withdrawal_rate <= 0.20:
        raise ValueError("Withdrawal rate must be between 0.5% and 20%.")
    return max(annual_spending - annual_income, 0.0) / withdrawal_rate


def future_value(current: float, annual_saving: float, years: float, annual_return: float) -> float:
    """Savings after `years` of yearly saving at a steady return (end-of-year deposits)."""
    if annual_return == 0:
        return current + annual_saving * years
    g = (1 + annual_return) ** years
    return current * g + annual_saving * (g - 1) / annual_return


def required_annual_saving(target: float, current: float, years: float, annual_return: float) -> float:
    """Yearly saving needed to reach `target`; 0 if current savings already get there."""
    if years <= 0:
        raise ValueError("Years must be greater than zero.")
    grown = future_value(current, 0.0, years, annual_return)
    if grown >= target:
        return 0.0
    if annual_return == 0:
        return (target - current) / years
    g = (1 + annual_return) ** years
    return (target - grown) * annual_return / (g - 1)


def real_return(nominal: float, inflation: float) -> float:
    """Return after inflation (the exact Fisher formula, not just a subtraction)."""
    return (1 + nominal) / (1 + inflation) - 1


def budget_total(monthly: dict[str, float]) -> float:
    """Annual spending from a monthly budget."""
    if any(v < 0 for v in monthly.values()):
        raise ValueError("Budget amounts cannot be negative.")
    return 12.0 * sum(monthly.values())


def employer_match(pay: float, own_saving: float, match_rate: float, match_cap: float) -> float:
    """Yearly employer match: `match_rate` of your saving, up to `match_cap` of your pay.

    Example: 50% match up to 6% of pay on a $60,000 salary is at most $1,800 a year,
    and only if you save at least $3,600 yourself.
    """
    if pay < 0 or own_saving < 0:
        raise ValueError("Pay and saving cannot be negative.")
    if not 0.0 <= match_rate <= 2.0 or not 0.0 <= match_cap <= 1.0:
        raise ValueError("Match rate must be 0-200% and the cap 0-100% of pay.")
    return match_rate * min(own_saving, match_cap * pay)


def monthly_future_value(monthly: float, years: float, annual_return: float) -> float:
    """What a steady monthly amount grows to, compounding monthly (end-of-month deposits)."""
    if monthly < 0 or years < 0:
        raise ValueError("Amount and years cannot be negative.")
    months = int(round(years * 12))
    if annual_return == 0:
        return monthly * months
    r = (1 + annual_return) ** (1 / 12) - 1
    return monthly * ((1 + r) ** months - 1) / r


def future_price(price: float, inflation: float, years: float) -> float:
    """What something costing `price` today costs after `years` of steady inflation."""
    return price * (1 + inflation) ** years


def todays_dollars(amount: float, inflation: float, years: float) -> float:
    """What an amount `years` from now is worth in today's purchasing power."""
    return amount / (1 + inflation) ** years
