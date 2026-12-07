import numpy as np
import pytest

from retiresim.strategies import FixedRealWithdrawal, PercentOfBalanceWithdrawal, get_strategy


def test_fixed_real_withdrawal_scales_with_inflation():
    strat = FixedRealWithdrawal(annual_amount=10000)
    balances = np.array([100000.0, 100000.0])
    inflation = np.array([1.0, 1.1])  # no inflation vs 10% cumulative inflation
    result = strat.withdrawal_for_year(0, balances, inflation)
    np.testing.assert_allclose(result, [10000.0, 11000.0])


def test_fixed_real_returns_uncapped_target():
    strat = FixedRealWithdrawal(annual_amount=10000)
    balances = np.array([5000.0])
    inflation = np.array([1.0])
    result = strat.withdrawal_for_year(0, balances, inflation)
    assert result[0] == 10000.0  # the strategy asks; the engine caps


def test_percent_of_balance_withdrawal():
    strat = PercentOfBalanceWithdrawal(percent=0.04)
    balances = np.array([100000.0, 50000.0])
    inflation = np.array([1.0, 1.0])
    result = strat.withdrawal_for_year(0, balances, inflation)
    np.testing.assert_allclose(result, [4000.0, 2000.0])


def test_percent_of_balance_never_negative():
    strat = PercentOfBalanceWithdrawal(percent=0.04)
    balances = np.array([0.0])
    inflation = np.array([1.0])
    result = strat.withdrawal_for_year(0, balances, inflation)
    assert result[0] == 0.0


def test_get_strategy_factory():
    s1 = get_strategy("fixed_real", annual_amount=5000)
    assert isinstance(s1, FixedRealWithdrawal)
    s2 = get_strategy("percent_of_balance", percent=0.05)
    assert isinstance(s2, PercentOfBalanceWithdrawal)
    with pytest.raises(ValueError):
        get_strategy("not_real")
