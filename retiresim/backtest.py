"""
backtest.py

Rolling-window historical backtest: instead of random draws, replay every
actual start year in the data (1966, 1967, ...) as one path. This answers
"what would have happened to someone who retired in year X?" and is how the
original 4% rule studies (Bengen 1994; Cooley, Hubbard and Walz 1998) worked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retiresim.data_loader import HistoricalReturns
from retiresim.engine import run_simulation
from retiresim.return_models import SimulatedReturns
from retiresim.scenario import Plan
from retiresim.statistics import _depletion_year_per_path


@dataclass
class BacktestResult:
    start_years: np.ndarray     # first calendar year of each window
    ending_real: np.ndarray     # ending balance in today's dollars
    depleted: np.ndarray        # bool per window
    real_balances: np.ndarray   # (n_windows, n_years + 1)

    @property
    def success_rate(self) -> float:
        return float(1.0 - self.depleted.mean()) if len(self.depleted) else float("nan")

    @property
    def worst_start_year(self) -> int:
        return int(self.start_years[np.argmin(self.ending_real)])


def run_backtest(plan: Plan, history: HistoricalReturns) -> BacktestResult:
    n = plan.n_years
    n_hist = len(history)
    if n_hist < n:
        raise ValueError(f"The data has {n_hist} years, but the plan needs {n} for a backtest.")
    n_windows = n_hist - n + 1
    idx = np.arange(n_windows)[:, None] + np.arange(n)[None, :]
    sr = SimulatedReturns(stock_returns=history.stock_returns[idx],
                          bond_returns=history.bond_returns[idx],
                          inflation=history.inflation[idx])
    cfg = plan.to_config()
    cfg.n_paths = n_windows
    res = run_simulation(cfg, sr, plan.make_strategy())
    years = np.asarray(history.years)[:n_windows] if hasattr(history, "years") \
        else np.arange(n_windows)
    return BacktestResult(start_years=years, ending_real=res.real_balances[:, -1],
                          depleted=_depletion_year_per_path(res.balances, cfg.accumulation_years) >= 0,
                          real_balances=res.real_balances)
