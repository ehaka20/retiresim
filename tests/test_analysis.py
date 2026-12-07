import numpy as np
import pytest

from retiresim.analysis import (allocation_frontier, compare_strategies,
                                max_sustainable_spending, sensitivity, spending_sweep)
from retiresim.backtest import run_backtest
from retiresim.data_loader import load_historical_returns
from retiresim.return_models import FatTailModel, MarketAssumptions
from retiresim.scenario import Plan, run_plan
from retiresim.statistics import compute_extended, depletion_curve, wilson_interval


@pytest.fixture(scope="module")
def history():
    return load_historical_returns("data/historical_returns.csv")


def test_sweep_is_monotone(history):
    p = spending_sweep(Plan(n_paths=1500), history, [20000, 40000, 60000, 80000])
    assert all(p[i] >= p[i + 1] for i in range(len(p) - 1))


def test_max_spending_hits_target(history):
    plan = Plan(n_paths=1500)
    best = max_sustainable_spending(plan, history, 0.9)
    ok = spending_sweep(plan, history, [best, best + 3000])
    assert ok[0] >= 0.9 and ok[1] < ok[0] + 1e-9


def test_same_seed_reproducible(history):
    a = run_plan(Plan(n_paths=500), history).balances
    b = run_plan(Plan(n_paths=500), history).balances
    assert np.array_equal(a, b)


def test_sensitivity_sorted(history):
    rows = sensitivity(Plan(n_paths=1000), history)
    swings = [r.swing for r in rows]
    assert swings == sorted(swings, reverse=True)


def test_frontier_shape(history):
    a, p = allocation_frontier(Plan(n_paths=800), history)
    assert len(a) == len(p) == 11 and ((0 <= p) & (p <= 1)).all()


def test_strategy_comparison_keys(history):
    out = compare_strategies(Plan(n_paths=800), history)
    assert set(out) == {"fixed_real", "guardrails", "dynamic", "percent_of_balance"}


def test_backtest_windows(history):
    b = run_backtest(Plan(n_paths=10, n_years=30), history)
    assert len(b.start_years) == len(history) - 30 + 1
    assert 0 <= b.success_rate <= 1


def test_backtest_needs_enough_data(history):
    with pytest.raises(ValueError):
        run_backtest(Plan(n_paths=10, n_years=len(history) + 5), history)


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(90, 100)
    assert lo < 0.9 < hi
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_depletion_curve_monotone(history):
    c = depletion_curve(run_plan(Plan(n_paths=800, annual_spending=60000), history))
    assert (np.diff(c) >= -1e-12).all()


def test_extended_stats(history):
    e = compute_extended(run_plan(Plan(n_paths=800), history), legacy_target_real=500000)
    assert e.success_interval[0] <= e.success_probability <= e.success_interval[1]
    assert 0 <= e.legacy_probability <= 1


def test_fat_tails_match_moments():
    a = MarketAssumptions(0.07, 0.17, 0.03, 0.06, 0.1, 0.025, 0.01)
    s = FatTailModel(a, df=5).simulate(200, 200, np.random.default_rng(0))
    assert s.stock_returns.mean() == pytest.approx(0.07, abs=0.01)
    assert s.stock_returns.std() == pytest.approx(0.17, rel=0.1)
    assert np.abs(s.stock_returns - 0.07).max() > 4 * 0.17 * 0.8   # visible fat tail


def test_block_bootstrap_keeps_runs(history):
    from retiresim.return_models import HistoricalBootstrapModel
    sr = HistoricalBootstrapModel(history, block_size=5).simulate(1, 10, np.random.default_rng(3))
    assert sr.stock_returns.shape == (1, 10)


def test_extended_stats_include_drawdown(history):
    e = compute_extended(run_plan(Plan(n_paths=500), history))
    assert 0 <= e.average_max_drawdown <= e.worst_max_drawdown <= 1
