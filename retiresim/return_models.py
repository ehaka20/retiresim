"""
return_models.py

Generates simulated annual stock, bond and inflation rates for every path
and year of the Monte Carlo simulation. Four models are available:

  - HistoricalBootstrapModel: resamples real historical years. With
    block_size > 1 it resamples runs of consecutive years ("block
    bootstrap"), which keeps the short-term persistence found in real
    markets (for example, a bear market that lasts several years).

  - GBMModel: Geometric Brownian Motion. Draws correlated normal returns
    using the mean, volatility and correlation estimated from the data.

  - StudentTModel: like GBMModel but with fat tails. Extreme years happen
    more often than a normal distribution allows, as in real markets.

  - AssumptionsModel: the same normal or fat-tailed draw, but with
    forward-looking assumptions typed in by the user instead of estimated
    from history. Historical averages may overstate what is likely next.

Every model returns arrays of shape (n_paths, n_years).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retiresim.data_loader import HistoricalReturns

INFLATION_FLOOR = -0.25   # keeps the price level strictly positive
INFLATION_CEILING = 0.50


@dataclass
class SimulatedReturns:
    """Simulated stock, bond and inflation paths. Shape: (n_paths, n_years)."""
    stock_returns: np.ndarray
    bond_returns: np.ndarray
    inflation: np.ndarray

    @property
    def n_paths(self) -> int:
        return self.stock_returns.shape[0]

    @property
    def n_years(self) -> int:
        return self.stock_returns.shape[1]

    def first_years(self, n_years: int) -> "SimulatedReturns":
        """The same paths cut down to their first `n_years` columns."""
        if not 1 <= n_years <= self.n_years:
            raise ValueError(f"n_years must be between 1 and {self.n_years}.")
        return SimulatedReturns(
            stock_returns=self.stock_returns[:, :n_years],
            bond_returns=self.bond_returns[:, :n_years],
            inflation=self.inflation[:, :n_years],
        )


@dataclass(frozen=True)
class MarketAssumptions:
    """Annual market assumptions as decimals (0.07 means 7%)."""
    stock_mean: float
    stock_std: float
    bond_mean: float
    bond_std: float
    correlation: float
    inflation_mean: float
    inflation_std: float

    def __post_init__(self):
        for name in ("stock_std", "bond_std", "inflation_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative.")
        if not -1.0 <= self.correlation <= 1.0:
            raise ValueError("correlation must be between -1 and 1.")
        for name in ("stock_mean", "bond_mean", "inflation_mean"):
            if not -0.5 <= getattr(self, name) <= 0.5:
                raise ValueError(f"{name} must be between -50% and 50%.")

    @classmethod
    def from_history(cls, history: HistoricalReturns) -> "MarketAssumptions":
        return cls(
            stock_mean=history.stock_mean, stock_std=history.stock_std,
            bond_mean=history.bond_mean, bond_std=history.bond_std,
            correlation=history.stock_bond_correlation,
            inflation_mean=history.inflation_mean,
            inflation_std=float(np.std(history.inflation, ddof=1)),
        )

    def covariance(self) -> np.ndarray:
        cov_sb = self.correlation * self.stock_std * self.bond_std
        return np.array([[self.stock_std ** 2, cov_sb],
                         [cov_sb, self.bond_std ** 2]])


class HistoricalBootstrapModel:
    """
    Resamples whole historical years (stock, bond and inflation together),
    so the real relationship between them is preserved. With block_size
    above 1, each draw is a run of consecutive years (wrapping around the
    end of the data), which also preserves multi-year patterns.
    """

    name = "historical_bootstrap"

    def __init__(self, history: HistoricalReturns, block_size: int = 1):
        if len(history) < 2:
            raise ValueError("Need at least 2 years of historical data to bootstrap from.")
        if block_size < 1:
            raise ValueError("block_size must be at least 1.")
        if block_size > len(history):
            raise ValueError("block_size cannot exceed the number of historical years.")
        self.history = history
        self.block_size = block_size

    def simulate(self, n_paths: int, n_years: int, rng: np.random.Generator) -> SimulatedReturns:
        n_hist = len(self.history)
        n_blocks = -(-n_years // self.block_size)          # ceiling division
        starts = rng.integers(0, n_hist, size=(n_paths, n_blocks))
        offsets = np.arange(self.block_size)
        idx = (starts[:, :, None] + offsets[None, None, :]) % n_hist
        idx = idx.reshape(n_paths, n_blocks * self.block_size)[:, :n_years]
        return SimulatedReturns(
            stock_returns=self.history.stock_returns[idx],
            bond_returns=self.history.bond_returns[idx],
            inflation=self.history.inflation[idx],
        )


def _draw_inflation(rng, mean, std, shape):
    return np.clip(rng.normal(mean, std, size=shape), INFLATION_FLOOR, INFLATION_CEILING)


class GBMModel:
    """
    Geometric Brownian Motion. Stock and bond returns come from a
    correlated multivariate normal distribution each year, using the mean,
    standard deviation and correlation estimated from the history.
    """

    name = "gbm"

    def __init__(self, history: HistoricalReturns):
        self.assumptions = MarketAssumptions.from_history(history)
        a = self.assumptions
        self.stock_mean, self.stock_std = a.stock_mean, a.stock_std
        self.bond_mean, self.bond_std = a.bond_mean, a.bond_std
        self.correlation = a.correlation
        self.inflation_mean, self.inflation_std = a.inflation_mean, a.inflation_std

    def simulate(self, n_paths: int, n_years: int, rng: np.random.Generator) -> SimulatedReturns:
        a = self.assumptions
        mean = np.array([a.stock_mean, a.bond_mean])
        draws = rng.multivariate_normal(mean, a.covariance(), size=n_paths * n_years)
        return SimulatedReturns(
            stock_returns=draws[:, 0].reshape(n_paths, n_years),
            bond_returns=draws[:, 1].reshape(n_paths, n_years),
            inflation=_draw_inflation(rng, a.inflation_mean, a.inflation_std, (n_paths, n_years)),
        )


class FatTailModel:
    """
    Correlated returns from a multivariate Student-t distribution, scaled
    so the mean and covariance match the assumptions. A lower `df`
    (degrees of freedom) means fatter tails. Stocks and bonds share one
    tail draw per year, so they tend to crash together.
    """

    name = "student_t"

    def __init__(self, assumptions: MarketAssumptions, df: float = 5.0):
        if df <= 2:
            raise ValueError("df must be greater than 2 so the variance exists.")
        self.assumptions = assumptions
        self.df = float(df)

    def simulate(self, n_paths: int, n_years: int, rng: np.random.Generator) -> SimulatedReturns:
        a = self.assumptions
        n = n_paths * n_years
        z = rng.multivariate_normal(np.zeros(2), a.covariance(), size=n)
        shock = np.sqrt(rng.chisquare(self.df, size=n) / self.df)
        t = z / shock[:, None] * np.sqrt((self.df - 2.0) / self.df)
        mean = np.array([a.stock_mean, a.bond_mean])
        draws = mean + t
        return SimulatedReturns(
            stock_returns=draws[:, 0].reshape(n_paths, n_years),
            bond_returns=draws[:, 1].reshape(n_paths, n_years),
            inflation=_draw_inflation(rng, a.inflation_mean, a.inflation_std, (n_paths, n_years)),
        )


class StudentTModel(FatTailModel):
    """FatTailModel with assumptions estimated from the historical data."""

    name = "student_t"

    def __init__(self, history: HistoricalReturns, df: float = 5.0):
        super().__init__(MarketAssumptions.from_history(history), df)


class AssumptionsModel:
    """
    Forward-looking model using assumptions typed in by the user. Returns
    are normal by default, or fat-tailed when `fat_tails` is True.
    """

    name = "assumptions"

    def __init__(self, assumptions: MarketAssumptions, fat_tails: bool = False, df: float = 5.0):
        self.assumptions = assumptions
        self.fat_tails = fat_tails
        self.df = df
        if fat_tails:
            self._inner = FatTailModel(assumptions, df)
        else:
            self._inner = _NormalFromAssumptions(assumptions)

    def simulate(self, n_paths: int, n_years: int, rng: np.random.Generator) -> SimulatedReturns:
        return self._inner.simulate(n_paths, n_years, rng)


class _NormalFromAssumptions:
    def __init__(self, assumptions: MarketAssumptions):
        self.assumptions = assumptions

    def simulate(self, n_paths, n_years, rng):
        a = self.assumptions
        mean = np.array([a.stock_mean, a.bond_mean])
        draws = rng.multivariate_normal(mean, a.covariance(), size=n_paths * n_years)
        return SimulatedReturns(
            stock_returns=draws[:, 0].reshape(n_paths, n_years),
            bond_returns=draws[:, 1].reshape(n_paths, n_years),
            inflation=_draw_inflation(rng, a.inflation_mean, a.inflation_std, (n_paths, n_years)),
        )


MODEL_NAMES = ("historical_bootstrap", "gbm", "student_t", "assumptions")


def get_model(name: str, history: HistoricalReturns, **params):
    """
    Factory so the UI and config files can pick a model by string name.
    Optional params: block_size (bootstrap), df (student_t / assumptions),
    assumptions (a MarketAssumptions, required for 'assumptions'),
    fat_tails (assumptions).
    """
    if name == "historical_bootstrap":
        return HistoricalBootstrapModel(history, block_size=int(params.get("block_size", 1)))
    if name == "gbm":
        return GBMModel(history)
    if name == "student_t":
        return StudentTModel(history, df=float(params.get("df", 5.0)))
    if name == "assumptions":
        assumptions = params.get("assumptions")
        if assumptions is None:
            raise ValueError("The 'assumptions' model needs a MarketAssumptions object.")
        return AssumptionsModel(assumptions, fat_tails=bool(params.get("fat_tails", False)),
                                df=float(params.get("df", 5.0)))
    raise ValueError(f"Unknown return model '{name}'. Choose from: {list(MODEL_NAMES)}")
