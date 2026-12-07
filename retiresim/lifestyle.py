"""
lifestyle.py

Everyday-life inputs that turn into the numbers the simulator needs: small
daily habits that could be invested, a lifestyle-based monthly budget, and
a table of what common purchases will cost by the time of retirement.

Every figure here is an editable planning default, not a quote. The point
is to let a person think in coffees, car payments and vacations and see the
retirement effect, instead of typing an abstract percentage.
"""
from __future__ import annotations

from dataclasses import dataclass

from retiresim import finance


@dataclass(frozen=True)
class Habit:
    name: str
    monthly: float          # what redirecting this habit saves each month
    detail: str


HABITS: tuple[Habit, ...] = (
    Habit("Daily coffee or energy drink", 150.0, "About $5 a day"),
    Habit("Two takeout meals a week, cooked at home", 240.0, "About $60 a week saved"),
    Habit("Cancel three unused subscriptions", 45.0, "Streaming and apps"),
    Habit("Used car instead of a new car payment", 400.0, "The monthly payment difference"),
)


def habit_result(monthly: float, years: float, nominal_return: float, inflation: float) -> dict:
    """What redirecting `monthly` dollars into investments grows to."""
    future = finance.monthly_future_value(monthly, years, nominal_return)
    deposited = monthly * 12 * years
    return {
        "deposited": deposited,
        "future": future,
        "todays": finance.todays_dollars(future, inflation, years),
        "growth": future - deposited,
    }


# --- lifestyle budget -------------------------------------------------------
HOUSING = {"Paid-off home": 900.0, "Downsized condo": 1_800.0, "Renting": 2_400.0}
HOUSING_NOTES = {
    "Paid-off home": "Property tax, utilities, internet and repairs",
    "Downsized condo": "Condo fee, property tax, utilities",
    "Renting": "Rent plus utilities and renter's insurance",
}
DINING = {"Home-cooked basics": 500.0, "Mostly home-cooked": 750.0, "Some dining out": 1_000.0,
          "Regular dining out": 1_300.0, "Frequent dining out": 1_700.0}
TRANSPORT = {"Car-free": 200.0, "One car": 700.0, "Two cars": 1_300.0}
HEALTH_JUMP_AGE = 75
HEALTH_EXTRA_GROWTH = 0.04   # real yearly increase in healthcare cost after the jump age


def healthcare_monthly(monthly_at_65: float, age: int) -> float:
    """Healthcare cost in today's dollars at a given age.

    Flat in today's dollars until 75, then rising 4% a year faster than
    inflation (an assumption: older people use more care).
    """
    if age < 50:
        raise ValueError("Enter an age of 50 or more.")
    extra_years = max(age - HEALTH_JUMP_AGE, 0)
    return monthly_at_65 * (1 + HEALTH_EXTRA_GROWTH) ** extra_years


def lifestyle_budget(housing: str, dining: str, car: str, healthcare_monthly_now: float,
                     trips_per_year: float, trip_cost: float, leisure_monthly: float) -> dict[str, float]:
    """Monthly budget by everyday category."""
    return {
        "Housing and utilities": HOUSING[housing],
        "Groceries and dining": DINING[dining],
        "Healthcare and medications": healthcare_monthly_now,
        "Transportation": TRANSPORT[car],
        "Fun, hobbies and travel": trips_per_year * trip_cost / 12 + leisure_monthly,
    }


# --- inflation translator ---------------------------------------------------
BASKET: tuple[tuple[str, float], ...] = (
    ("Weekly grocery cart", 150.0),
    ("Gallon of gas", 3.50),
    ("Dinner out for two", 75.0),
    ("Movie ticket", 14.0),
    ("Monthly electric bill", 140.0),
    ("Car insurance, per month", 160.0),
)


def price_table(inflation: float, years: float) -> list[tuple[str, float, float]]:
    """(item, price today, price after `years`) for each basket item."""
    return [(name, price, finance.future_price(price, inflation, years)) for name, price in BASKET]
