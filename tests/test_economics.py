"""Tests for fees, taxes, income, contributions, lump sums, and real dollars."""
import numpy as np
import pytest

from retiresim.engine import (IncomeStream, LumpSum, ScenarioConfig, TaxProfile,
                              run_simulation)
from retiresim.return_models import SimulatedReturns
from retiresim.strategies import FixedRealWithdrawal


def flat(n_paths, n_years, stock=0.0, bond=0.0, infl=0.0):
    f = lambda v: np.full((n_paths, n_years), v)
    return SimulatedReturns(f(stock), f(bond), f(infl))


def test_fee_reduces_growth():
    cfg = ScenarioConfig(1000, 1.0, 1, 1, annual_fee=0.01)
    r = run_simulation(cfg, flat(1, 1, stock=0.10), FixedRealWithdrawal(0))
    assert r.balances[0, 1] == pytest.approx(1000 * 1.09)
    assert r.fees[0, 0] == pytest.approx(10)


def test_tax_gross_up_pretax():
    tax = TaxProfile(pretax_share=1, roth_share=0, taxable_share=0, pretax_rate=0.20)
    cfg = ScenarioConfig(10000, 0.5, 1, 1, taxes=tax)
    r = run_simulation(cfg, flat(1, 1), FixedRealWithdrawal(800))
    assert r.withdrawals[0, 0] == pytest.approx(1000)   # 800 / (1 - 0.2)
    assert r.taxes[0, 0] == pytest.approx(200)
    assert r.spending[0, 0] == pytest.approx(800)


def test_roth_is_untaxed():
    tax = TaxProfile(pretax_share=0, roth_share=1, taxable_share=0, pretax_rate=0.3)
    assert tax.withdrawal_tax_rate == 0


def test_bad_account_shares_rejected():
    with pytest.raises(ValueError):
        TaxProfile(pretax_share=0.5, roth_share=0.5, taxable_share=0.5)


def test_income_reduces_withdrawal():
    cfg = ScenarioConfig(10000, 0.5, 2, 1, income_streams=(IncomeStream("SS", 1, 600),))
    r = run_simulation(cfg, flat(1, 2), FixedRealWithdrawal(1000))
    assert r.withdrawals[0, 0] == 1000
    assert r.withdrawals[0, 1] == pytest.approx(400)


def test_surplus_income_is_reinvested():
    cfg = ScenarioConfig(1000, 0.5, 1, 1, income_streams=(IncomeStream("P", 0, 500),))
    r = run_simulation(cfg, flat(1, 1), FixedRealWithdrawal(100))
    assert r.withdrawals[0, 0] == 0
    assert r.balances[0, 1] == pytest.approx(1400)


def test_locked_pension_loses_purchasing_power():
    cola = IncomeStream("a", 0, 100, True)
    fixed = IncomeStream("b", 0, 100, False)
    infl = flat(1, 3, infl=0.10)
    ra = run_simulation(ScenarioConfig(1e6, .5, 3, 1, income_streams=(cola,)), infl, FixedRealWithdrawal(0))
    rb = run_simulation(ScenarioConfig(1e6, .5, 3, 1, income_streams=(fixed,)), infl, FixedRealWithdrawal(0))
    assert ra.income[0, 2] > rb.income[0, 2] or ra.income[0, 2] == pytest.approx(rb.income[0, 2])
    # fixed stream is locked at the year-0 price level (1.1), so nominal stays 110
    assert rb.income[0, 2] == pytest.approx(110)
    assert ra.income[0, 2] == pytest.approx(100 * 1.1 ** 3)


def test_accumulation_contributions():
    cfg = ScenarioConfig(0, 0.5, 3, 1, accumulation_years=2, annual_contribution=100)
    r = run_simulation(cfg, flat(1, 3), FixedRealWithdrawal(50))
    assert r.contributions[0, :2].tolist() == [100, 100]
    assert r.balances[0, 2] == pytest.approx(200)
    assert r.withdrawals[0, 2] == pytest.approx(50)


def test_lump_sum_is_spent():
    cfg = ScenarioConfig(1000, 0.5, 2, 1, lump_sums=(LumpSum("roof", 1, 300),))
    r = run_simulation(cfg, flat(1, 2), FixedRealWithdrawal(0))
    assert r.withdrawals[0, 1] == pytest.approx(300)


def test_real_balances_deflate():
    cfg = ScenarioConfig(1000, 0.5, 1, 1)
    r = run_simulation(cfg, flat(1, 1, infl=0.10), FixedRealWithdrawal(0))
    assert r.real_balances[0, 1] == pytest.approx(1000 / 1.1)


def test_config_validation():
    with pytest.raises(ValueError):
        ScenarioConfig(1000, 0.5, 5, 1, accumulation_years=5)
    with pytest.raises(ValueError):
        ScenarioConfig(1000, 1.5, 5, 1)


def test_fixed_payment_is_not_inflated_and_ends():
    from retiresim.engine import FixedPayment
    pay = FixedPayment("Mortgage", 1000, 0, 2)
    cfg = ScenarioConfig(100000, 0.5, 3, 1, payments=(pay,))
    r = run_simulation(cfg, flat(1, 3, infl=0.10), FixedRealWithdrawal(0))
    assert r.withdrawals[0, 0] == pytest.approx(1000)
    assert r.withdrawals[0, 1] == pytest.approx(1000)   # same nominal dollars despite inflation
    assert r.withdrawals[0, 2] == 0                      # paid off


def test_income_end_year():
    cfg = ScenarioConfig(1e6, .5, 4, 1,
                         income_streams=(IncomeStream("Part-time", 1, 100, False, end_year=3),))
    r = run_simulation(cfg, flat(1, 4), FixedRealWithdrawal(0))
    assert r.income[0].tolist() == [0, 100, 100, 0]
