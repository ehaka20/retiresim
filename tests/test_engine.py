import numpy as np
import pytest

from retiresim.engine import ScenarioConfig, run_simulation
from retiresim.return_models import SimulatedReturns
from retiresim.strategies import FixedRealWithdrawal, PercentOfBalanceWithdrawal


def _flat_returns(n_paths, n_years, stock_return, bond_return, inflation=0.0):
    return SimulatedReturns(
        stock_returns=np.full((n_paths, n_years), stock_return),
        bond_returns=np.full((n_paths, n_years), bond_return),
        inflation=np.full((n_paths, n_years), inflation),
    )


def test_zero_volatility_matches_compound_interest():
    """The key correctness check referenced in the project spec: with a
    constant return and no withdrawals, the simulation must exactly match
    the closed-form compound interest formula."""
    n_years = 20
    annual_return = 0.06
    starting_balance = 50000.0

    config = ScenarioConfig(
        starting_balance=starting_balance, stock_allocation=1.0,
        n_years=n_years, n_paths=3, seed=1)
    sim_returns = _flat_returns(3, n_years, annual_return, annual_return)
    strategy = FixedRealWithdrawal(annual_amount=0.0)

    result = run_simulation(config, sim_returns, strategy)
    expected = starting_balance * (1 + annual_return) ** n_years

    np.testing.assert_allclose(result.balances[:, -1], expected, rtol=1e-10)


def test_zero_return_fixed_withdrawal_depletion_year():
    """With a 0% return and a fixed withdrawal, the money should run out
    at exactly balance / withdrawal years (hand-calculable)."""
    starting_balance = 40000.0
    annual_withdrawal = 10000.0
    n_years = 10

    config = ScenarioConfig(
        starting_balance=starting_balance, stock_allocation=0.5,
        n_years=n_years, n_paths=1, seed=1)
    sim_returns = _flat_returns(1, n_years, 0.0, 0.0)
    strategy = FixedRealWithdrawal(annual_amount=annual_withdrawal)

    result = run_simulation(config, sim_returns, strategy)
    # Balance after each year: 30k, 20k, 10k, 0, 0, 0...
    expected = [40000, 30000, 20000, 10000, 0, 0, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(result.balances[0], expected)


def test_depleted_path_stays_at_zero():
    config = ScenarioConfig(
        starting_balance=1000.0, stock_allocation=0.5, n_years=5, n_paths=1, seed=1)
    sim_returns = _flat_returns(1, 5, -0.5, -0.5)  # big losses
    strategy = FixedRealWithdrawal(annual_amount=5000.0)  # more than the balance
    result = run_simulation(config, sim_returns, strategy)
    assert result.balances[0, -1] == 0.0
    assert np.all(result.balances[0, 1:] >= 0.0)


def test_withdrawal_never_exceeds_balance():
    config = ScenarioConfig(
        starting_balance=1000.0, stock_allocation=0.5, n_years=5, n_paths=1, seed=1)
    sim_returns = _flat_returns(1, 5, 0.0, 0.0)
    strategy = FixedRealWithdrawal(annual_amount=999999.0)
    result = run_simulation(config, sim_returns, strategy)
    assert np.all(result.withdrawals <= 1000.0)


def test_percent_strategy_balance_never_negative():
    config = ScenarioConfig(
        starting_balance=10000.0, stock_allocation=0.5, n_years=30, n_paths=1, seed=1)
    sim_returns = _flat_returns(1, 30, -0.1, -0.1)
    strategy = PercentOfBalanceWithdrawal(percent=0.5)
    result = run_simulation(config, sim_returns, strategy)
    assert np.all(result.balances >= 0.0)


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        ScenarioConfig(starting_balance=-100, stock_allocation=0.5, n_years=10, n_paths=10)
    with pytest.raises(ValueError):
        ScenarioConfig(starting_balance=100, stock_allocation=1.5, n_years=10, n_paths=10)
    with pytest.raises(ValueError):
        ScenarioConfig(starting_balance=100, stock_allocation=0.5, n_years=0, n_paths=10)
    with pytest.raises(ValueError):
        ScenarioConfig(starting_balance=100, stock_allocation=0.5, n_years=10, n_paths=0)


def test_engine_caps_withdrawal_at_balance():
    import numpy as np
    from retiresim.engine import ScenarioConfig, run_simulation
    from retiresim.return_models import SimulatedReturns
    from retiresim.strategies import FixedRealWithdrawal
    z = np.zeros((1, 2))
    sr = SimulatedReturns(stock_returns=z, bond_returns=z, inflation=z)
    cfg = ScenarioConfig(5000, 0.5, 2, 1)
    res = run_simulation(cfg, sr, FixedRealWithdrawal(10000))
    assert res.withdrawals[0, 0] == 5000
    assert res.balances[0, 1] == 0 and res.shortfall[0, 0] == 5000
