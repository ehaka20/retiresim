import pytest

from retiresim.finance import (Mortgage, balance_after_extra_payments, budget_total,
                               future_value, real_return, required_annual_saving,
                               retirement_number)


def test_known_mortgage_payment():
    m = Mortgage(200_000, 0.06, 30)
    assert m.monthly_payment == pytest.approx(1199.10, abs=0.01)
    assert m.total_interest == pytest.approx(231_676, abs=5)


def test_mortgage_pays_off_to_zero():
    m = Mortgage(350_000, 0.0675, 25)
    assert m.yearly_balances()[-1] == pytest.approx(0, abs=0.01)
    assert m.yearly_balances()[0] == 350_000
    interest, principal = m.yearly_interest_and_principal()
    assert principal.sum() == pytest.approx(350_000, abs=0.01)
    assert interest.sum() == pytest.approx(m.total_interest, abs=0.5)


def test_zero_rate_and_empty_mortgage():
    assert Mortgage(120_000, 0.0, 10).monthly_payment == 1000
    assert Mortgage(0, 0.05, 10).monthly_payment == 0
    assert Mortgage(100_000, 0.05, 0).monthly_payment == 0


def test_extra_payments_save_interest():
    m = Mortgage(200_000, 0.06, 30)
    months, interest = balance_after_extra_payments(m, 300)
    assert months < 360 and interest < m.total_interest


def test_invalid_mortgage():
    with pytest.raises(ValueError):
        Mortgage(-1, 0.05, 10)
    with pytest.raises(ValueError):
        Mortgage(1000, 0.5, 10)


def test_retirement_number_four_percent_rule():
    assert retirement_number(40_000, 0, 0.04) == 1_000_000
    assert retirement_number(40_000, 15_000, 0.04) == 625_000
    assert retirement_number(10_000, 20_000) == 0
    with pytest.raises(ValueError):
        retirement_number(10_000, 0, 0)


def test_savings_goal_round_trip():
    need = required_annual_saving(1_000_000, 100_000, 20, 0.05)
    assert future_value(100_000, need, 20, 0.05) == pytest.approx(1_000_000, rel=1e-9)
    assert required_annual_saving(100, 1_000_000, 10, 0.05) == 0
    assert required_annual_saving(1000, 0, 10, 0) == 100


def test_real_return_and_budget():
    assert real_return(0.07, 0.03) == pytest.approx(0.038834, abs=1e-6)
    assert budget_total({"a": 1000, "b": 500}) == 18_000
    with pytest.raises(ValueError):
        budget_total({"a": -1})
