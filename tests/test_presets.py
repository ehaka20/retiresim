import pytest

from retiresim.presets import PRESETS, plan_from_json, plan_to_json
from retiresim.report import build_html_report, outlook_detail, yearly_csv, yearly_table
from retiresim.scenario import Plan, plan_problems, run_plan
from retiresim.statistics import compute_extended


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_round_trips(name):
    plan = PRESETS[name]
    assert plan_from_json(plan_to_json(plan)) == plan


def test_every_preset_runs(history):
    for plan in PRESETS.values():
        res = run_plan(plan.with_(n_paths=300), history)
        assert res.balances.shape == (300, plan.n_years + 1)


def test_bad_scenario_file_rejected():
    with pytest.raises(ValueError):
        plan_from_json("not json")
    with pytest.raises(ValueError):
        plan_from_json('{"bogus": 1}')
    with pytest.raises(ValueError):
        plan_from_json('{"stock_allocation": 4}')


def test_html_report_contents(history):
    plan = Plan(n_paths=400)
    stats = compute_extended(run_plan(plan, history))
    html = build_html_report(plan, stats, "Fixed", "Bootstrap", "test data")
    assert "RetireSim report" in html and "test data" in html


def test_yearly_table(history):
    res = run_plan(Plan(n_paths=300), history)
    df = yearly_table(res)
    assert len(df) == res.balances.shape[1] and "balance_p50" in df
    assert yearly_csv(res).startswith("year,")


def test_warnings_and_labels():
    assert plan_problems(Plan(annual_spending=90_000))
    assert "nearly every" in outlook_detail(0.95)
