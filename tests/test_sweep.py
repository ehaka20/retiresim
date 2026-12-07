import numpy as np
import pytest

from retiresim.engine import ScenarioConfig
from retiresim.return_models import HistoricalBootstrapModel, SimulatedReturns
from retiresim.sweep import max_sustainable_withdrawal, sweep_withdrawals


def _flat_returns(n_paths, n_years, annual_return=0.0, inflation=0.0):
    return SimulatedReturns(
        stock_returns=np.full((n_paths, n_years), annual_return),
        bond_returns=np.full((n_paths, n_years), annual_return),
        inflation=np.full((n_paths, n_years), inflation),
    )


def _bootstrap_setup(history, n_paths=2000, n_years=30, balance=1_000_000.0, seed=11):
    config = ScenarioConfig(
        starting_balance=balance, stock_allocation=0.6,
        n_years=n_years, n_paths=n_paths, seed=seed)
    sim = HistoricalBootstrapModel(history).simulate(
        n_paths, n_years, np.random.default_rng(seed))
    return config, sim


def test_zero_withdrawal_always_succeeds(history):
    config, sim = _bootstrap_setup(history)
    points = sweep_withdrawals(config, sim, [0.0])
    assert points[0].success_probability == 1.0


def test_success_never_increases_as_withdrawal_grows(history):
    config, sim = _bootstrap_setup(history)
    amounts = [20_000, 40_000, 60_000, 80_000, 100_000, 150_000]
    points = sweep_withdrawals(config, sim, amounts)
    success = [p.success_probability for p in points]
    assert all(a >= b for a, b in zip(success, success[1:]))
    assert success[0] > success[-1]


def test_sweep_returns_amounts_in_order(history):
    config, sim = _bootstrap_setup(history, n_paths=200)
    points = sweep_withdrawals(config, sim, [10_000, 30_000])
    assert [p.annual_withdrawal for p in points] == [10_000.0, 30_000.0]


def test_sweep_rejects_empty_and_negative(history):
    config, sim = _bootstrap_setup(history, n_paths=100)
    with pytest.raises(ValueError):
        sweep_withdrawals(config, sim, [])
    with pytest.raises(ValueError):
        sweep_withdrawals(config, sim, [-1.0])


def test_max_sustainable_matches_hand_calculation():
    """0% return, no inflation, $300k over 30 years: the money lasts as
    long as the withdrawal stays under $10,000/year. At exactly $10,000 the
    balance lands on zero in year 30, which counts as depleted, so the
    answer must sit just under $10,000."""
    config = ScenarioConfig(
        starting_balance=300_000.0, stock_allocation=0.5,
        n_years=30, n_paths=10, seed=1)
    sim = _flat_returns(10, 30)
    result = max_sustainable_withdrawal(config, sim, target_success=0.9, tolerance=10.0)
    assert 9_900 < result < 10_000


def test_max_sustainable_meets_target_on_real_data(history):
    config, sim = _bootstrap_setup(history, balance=1_000_000.0)
    target = 0.90
    amount = max_sustainable_withdrawal(config, sim, target_success=target)
    at_amount = sweep_withdrawals(config, sim, [amount])[0].success_probability
    assert at_amount >= target
    # A noticeably larger withdrawal should miss the target.
    above = sweep_withdrawals(config, sim, [amount + 5_000])[0].success_probability
    assert above < target


def test_max_sustainable_zero_balance_returns_zero():
    config = ScenarioConfig(
        starting_balance=0.0, stock_allocation=0.5, n_years=10, n_paths=5, seed=1)
    assert max_sustainable_withdrawal(config, _flat_returns(5, 10)) == 0.0


def test_max_sustainable_invalid_arguments():
    config = ScenarioConfig(
        starting_balance=1000.0, stock_allocation=0.5, n_years=5, n_paths=5, seed=1)
    sim = _flat_returns(5, 5)
    with pytest.raises(ValueError):
        max_sustainable_withdrawal(config, sim, target_success=0.0)
    with pytest.raises(ValueError):
        max_sustainable_withdrawal(config, sim, target_success=1.5)
    with pytest.raises(ValueError):
        max_sustainable_withdrawal(config, sim, tolerance=0)
