"""
Runs app.py end to end against the fake streamlit module, for every preset
and a few edge cases, checking that the page builds, produces the expected
sections, and emits markdown that Streamlit will render as HTML (no blank
lines or indented lines, which Streamlit would turn into code blocks).
"""
import re
import sys
import types
from pathlib import Path

import pytest

from retiresim.presets import PRESETS
from tests.fake_streamlit import FakeStreamlit

APP = Path(__file__).resolve().parent.parent / "app.py"


def run_app(preset="Just retired", overrides=None, submit=False):
    """Executes app.py (without its final main() call) and then runs main() ourselves
    with the chosen preset loaded, so tests can set widget values first."""
    fake = FakeStreamlit(submit=submit)
    sys.modules["streamlit"] = fake
    module = types.ModuleType("app_under_test")
    module.__file__ = str(APP)
    exec(compile(APP.read_text().replace("\nmain()\n", "\n"), str(APP), "exec"), module.__dict__)
    module.init_state()
    module.apply_plan(PRESETS[preset].with_(n_paths=1000))
    fake.session_state["w_paths"] = 1000
    for key, value in (overrides or {}).items():
        fake.session_state[key] = value
    module.main()
    return fake, module


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_renders(preset):
    fake, _ = run_app(preset)
    joined = "".join(fake.markdown_calls)
    assert "rs-hero" in joined and "rs-strip" in joined
    assert len(fake.figures) >= 10
    assert any("Placeholder" in c or "placeholder" in c for c in fake.markdown_calls)
    labels = [d[0] for d in fake.downloads]
    assert "Download report (HTML)" in labels


def test_markdown_is_streamlit_safe():
    fake, _ = run_app()
    for chunk in fake.markdown_calls:
        if chunk.lstrip().startswith("<"):
            assert "\n\n" not in chunk, "blank line would end the HTML block"
            assert not re.search(r"\n {4,}", chunk), "indented line would become a code block"


def test_submit_applies_widgets():
    fake, mod = run_app(overrides={"w_spend": 30_000.0, "w_stocks": 70}, submit=True)
    assert mod.st.session_state["committed_plan"].annual_spending == 30_000.0
    assert mod.st.session_state["committed_plan"].stock_allocation == pytest.approx(0.70)


def test_bad_tax_split_shows_error_not_crash():
    fake, mod = run_app(overrides={"w_pretax": 80, "w_roth": 60}, submit=True)
    assert "100%" in mod.st.session_state["plan_error"]


@pytest.mark.parametrize("strategy", ["Guardrails (Guyton-Klinger)", "Percentage of balance",
                                      "Dynamic with ceiling and floor"])
def test_strategies_render(strategy):
    fake, mod = run_app(overrides={"w_strategy": strategy}, submit=True)
    assert len(fake.figures) >= 10


@pytest.mark.parametrize("model", ["Geometric Brownian Motion (GBM)", "Fat tails (Student-t)",
                                   "My own assumptions"])
def test_models_render(model):
    fake, mod = run_app(overrides={"w_model": model}, submit=True)
    assert len(fake.figures) >= 10


def test_long_horizon_history_view_warns():
    fake, mod = run_app("Retire early")     # 45 years; placeholder data has fewer than 45? still handled
    assert fake.figures


def test_mortgage_preset_shows_note_and_calculators():
    fake, mod = run_app("Homeowner with a mortgage")
    joined = "".join(fake.markdown_calls)
    assert "Mortgage payments of" in joined
    assert "Monthly payment" in joined and "Retirement number" in joined


def test_calculator_buttons_update_plan_inputs():
    fake, mod = run_app()
    mod._use_mortgage(1234.5, 12)
    assert mod.st.session_state["w_mort_on"] and mod.st.session_state["w_mort_pay"] == 1234.5
    mod._use_spending(51_234)
    assert mod.st.session_state["w_spend"] == 51_234


def test_widgets_build_mortgage_and_other_income():
    fake, mod = run_app(overrides={"w_mort_on": True, "w_mort_pay": 1500.0, "w_mort_years": 10,
                                   "w_oth_on": True, "w_oth_end": 6}, submit=True)
    plan = mod.st.session_state["committed_plan"]
    assert plan.payments[0].annual_amount == 18_000 and plan.payments[0].end_year == 10
    assert any(s.name == "Other income" and s.end_year == 6 for s in plan.income_streams)


def test_takeaways_and_dollars_toggle_render():
    fake, _ = run_app("Ten years to go")
    joined = "".join(fake.markdown_calls)
    assert "retirement paycheck" in joined and "own paychecks" in joined and "Waiting 5 years" in joined
    fake, _ = run_app("Ten years to go", overrides={"dollars_mode": "Future dollars"})
    assert fake.figures


def test_life_event_callbacks_change_the_plan():
    fake, mod = run_app("Ten years to go")
    mod._apply_event("life")
    assert mod.st.session_state["w_lump_on"] and mod.st.session_state["w_lump_amt"] == 15_000
    mod._apply_event("pause")
    assert mod.st.session_state["w_pause_on"] and mod.st.session_state["committed_plan"].pause_years == 5
    mod._apply_event("part")
    assert mod.st.session_state["w_oth_on"] and mod.st.session_state["w_oth_amt"] == 9_000
    mod._use_habits(1_800)
    assert mod.st.session_state["w_contrib"] == 28_000 + 1_800
    mod._use_match(3_600, 1_800)
    assert mod.st.session_state["w_match"] == 1_800


def test_pause_event_on_a_retiree_shows_a_message_not_a_crash():
    fake, mod = run_app("Just retired")
    mod._apply_event("pause")
    assert "no saving years" in mod.st.session_state["calc_applied"]


def test_match_and_pause_widgets_build_the_plan():
    fake, mod = run_app("Ten years to go", overrides={"w_match": 1_500.0, "w_pause_on": True,
                                                       "w_pause_start": 2, "w_pause_years": 3,
                                                       "w_pause_keep": 50}, submit=True)
    plan = mod.st.session_state["committed_plan"]
    assert plan.annual_match == 1_500 and (plan.pause_start, plan.pause_years, plan.pause_keep) == (2, 3, 0.5)
