"""Tests for the everyday-life features: employer match, saving pause, habits,
lifestyle budget, price translator, plain-English takeaways and life events."""
import numpy as np
import pytest

from retiresim import events, finance, lifestyle, takeaways
from retiresim.engine import ScenarioConfig, run_simulation
from retiresim.presets import PRESETS, plan_from_json, plan_to_json
from retiresim.scenario import Plan, run_plan, simulate_returns
from retiresim.statistics import compute_extended, depletion_curve, success_mask
from retiresim.return_models import SimulatedReturns
from retiresim.strategies import FixedRealWithdrawal


def flat_returns(n_paths, n_years, stock=0.0):
    z = np.zeros((n_paths, n_years))
    return SimulatedReturns(stock_returns=z + stock, bond_returns=z + stock, inflation=z.copy())


def config(**kw):
    base = dict(starting_balance=10_000, stock_allocation=1.0, n_years=6, n_paths=3, accumulation_years=4)
    base.update(kw)
    return ScenarioConfig(**base)


def contributions(cfg):
    return run_simulation(cfg, flat_returns(cfg.n_paths, cfg.n_years), FixedRealWithdrawal(1_000)).contributions[0]


# --- finance helpers -------------------------------------------------------
def test_employer_match_known_cases():
    assert finance.employer_match(60_000, 3_600, 0.5, 0.06) == 1_800
    assert finance.employer_match(60_000, 1_800, 0.5, 0.06) == 900          # saves less, gets less
    assert finance.employer_match(60_000, 10_000, 0.5, 0.06) == 1_800      # capped
    with pytest.raises(ValueError):
        finance.employer_match(-1, 0, 0.5, 0.06)


def test_monthly_future_value_and_prices():
    assert finance.monthly_future_value(100, 10, 0.0) == 12_000
    assert finance.monthly_future_value(150, 35, 0.07) == pytest.approx(256_712, rel=1e-3)
    assert finance.future_price(150, 0.03, 30) == pytest.approx(364.09, abs=0.01)
    assert finance.todays_dollars(finance.future_price(100, 0.03, 20), 0.03, 20) == pytest.approx(100)


# --- engine ----------------------------------------------------------------
def test_match_adds_to_saving():
    row = contributions(config(annual_contribution=3_000, annual_match=1_000))
    assert list(row[:4]) == [4_000] * 4 and row[4] == 0


def test_pause_stops_or_reduces_saving():
    stopped = contributions(config(annual_contribution=3_000, pause_start=1, pause_years=2))
    assert list(stopped[:4]) == [3_000, 0, 0, 3_000]
    halved = contributions(config(annual_contribution=3_000, pause_start=0, pause_years=2, pause_keep=0.5))
    assert list(halved[:4]) == [1_500, 1_500, 3_000, 3_000]


def test_pause_and_match_validation():
    with pytest.raises(ValueError):
        config(annual_match=-1)
    with pytest.raises(ValueError):
        config(pause_keep=1.5)
    with pytest.raises(ValueError):
        config(pause_years=-1)


def test_expense_during_saving_years_reduces_balance():
    from retiresim.engine import LumpSum
    plain = run_simulation(config(annual_contribution=2_000), flat_returns(3, 6), FixedRealWithdrawal(1_000))
    hit = run_simulation(config(annual_contribution=2_000, lump_sums=(LumpSum("Roof", 1, 5_000),)),
                         flat_returns(3, 6), FixedRealWithdrawal(1_000))
    assert plain.balances[0, 4] - hit.balances[0, 4] == pytest.approx(5_000)


def test_empty_start_or_big_bill_while_saving_is_not_running_out(history):
    plan = Plan(starting_balance=0, annual_spending=10_000, n_years=40, accumulation_years=25,
                annual_contribution=6_000, n_paths=500)
    result = run_plan(plan, history)
    assert depletion_curve(result)[:26].max() == 0
    assert success_mask(result).mean() > 0.5


def test_plan_json_round_trip_keeps_new_fields():
    plan = PRESETS["First job at 22"]
    again = plan_from_json(plan_to_json(plan.with_(pause_start=2, pause_years=3, pause_keep=0.25)))
    assert again.annual_match == plan.annual_match
    assert (again.pause_start, again.pause_years, again.pause_keep) == (2, 3, 0.25)


# --- lifestyle -------------------------------------------------------------
def test_habit_result_matches_finance():
    r = lifestyle.habit_result(150, 35, 0.07, 0.025)
    assert r["future"] == pytest.approx(256_712, rel=1e-3)
    assert r["deposited"] == 150 * 12 * 35
    assert r["todays"] < r["future"] and r["growth"] > 0


def test_healthcare_rises_after_75():
    assert lifestyle.healthcare_monthly(650, 70) == 650
    assert lifestyle.healthcare_monthly(650, 75) == 650
    assert lifestyle.healthcare_monthly(650, 85) == pytest.approx(650 * 1.04 ** 10)
    with pytest.raises(ValueError):
        lifestyle.healthcare_monthly(650, 30)


def test_lifestyle_budget_totals():
    b = lifestyle.lifestyle_budget("Renting", "Home-cooked basics", "Car-free", 650, 2, 3_000, 300)
    assert b["Housing and utilities"] == 2_400 and b["Transportation"] == 200
    assert b["Fun, hobbies and travel"] == pytest.approx(2 * 3_000 / 12 + 300)
    assert finance.budget_total(b) == pytest.approx(12 * sum(b.values()))


def test_price_table_matches_the_blueprint_example():
    cart = dict((n, f) for n, _, f in lifestyle.price_table(0.03, 30))["Weekly grocery cart"]
    assert cart == pytest.approx(364.1, abs=0.2)     # about $365 a week in 30 years


# --- takeaways and events ---------------------------------------------------
def test_takeaways_for_a_saver(history):
    plan = PRESETS["Ten years to go"].with_(n_paths=1000)
    result = run_plan(plan, history)
    lines = takeaways.build_takeaways(plan, result, simulate_returns(plan, history))
    assert len(lines) == 3
    assert "retirement paycheck" in lines[0] and "own paychecks" in lines[1] and "Waiting 5 years" in lines[2]


def test_takeaways_for_a_retiree_skip_saving_sentences(history):
    plan = PRESETS["Just retired"].with_(n_paths=500)
    result = run_plan(plan, history)
    lines = takeaways.build_takeaways(plan, result, simulate_returns(plan, history))
    assert len(lines) == 1 and "retirement paycheck" in lines[0]


def test_cost_of_waiting_grows_with_saving():
    low = Plan(accumulation_years=20, annual_contribution=5_000)
    high = Plan(accumulation_years=20, annual_contribution=10_000)
    assert takeaways.cost_of_waiting(high, 0.04) > takeaways.cost_of_waiting(low, 0.04) > 0
    assert takeaways.cost_of_waiting(Plan(), 0.04) is None


def test_events_change_the_plan():
    saver = PRESETS["Ten years to go"]
    assert events.life_happens(saver).lump_sums[0].amount == 15_000
    paused = events.pause_saving(saver)
    assert paused.pause_years == 5 and paused.pause_keep == 0
    part = events.part_time_work(saver)
    stream = next(s for s in part.income_streams if s.name == "Other income")
    assert stream.annual_amount == 9_000 and stream.start_year == saver.accumulation_years
    with pytest.raises(ValueError):
        events.pause_saving(PRESETS["Just retired"])
    labels = [l for l, _ in events.curveballs(PRESETS["Just retired"])]
    assert not any("Pause" in l for l in labels)


def test_events_hurt_or_help_in_the_expected_direction(history):
    plan = PRESETS["Ten years to go"].with_(n_paths=3000)
    base = compute_extended(run_plan(plan, history)).success_probability
    hurt = compute_extended(run_plan(events.life_happens(plan), history)).success_probability
    paused = compute_extended(run_plan(events.pause_saving(plan), history)).success_probability
    work = compute_extended(run_plan(events.part_time_work(plan), history)).success_probability
    assert hurt <= base and paused < base and work >= base


def test_first_job_preset_is_valid_and_reasonable(history):
    plan = PRESETS["First job at 22"]
    assert plan.accumulation_years == 43 and plan.annual_match > 0
    p = compute_extended(run_plan(plan.with_(n_paths=1000), history)).success_probability
    assert 0.2 < p < 1.0
