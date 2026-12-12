"""
app.py

RetireSim web application (Streamlit).

The sidebar holds one form describing the household's plan. Pressing
"Run simulation" commits the form; the main area then shows a headline
result and seven views:

  Overview       how the balance can unfold, and the spread of outcomes
  Cash flow      where each year's spending comes from, taxes and fees
  Risk           how fast money runs out, bad-start risk, model comparison
  Strategies     the same futures under four ways of spending
  What if        the most you can spend, and what the result is sensitive to
  History        a replay of every real starting year in the data
  Data & method  the data in use, assumptions, and how the model works

All simulation logic lives in the retiresim package. This file only builds
the page and calls into it.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from retiresim import analysis, charts, ui
from retiresim.backtest import run_backtest
from retiresim.data_loader import DataLoadError, load_historical_returns
from retiresim.datasource import DataInfo, describe_default, describe_upload
from retiresim.engine import FixedPayment, IncomeStream, LumpSum, TaxProfile
from retiresim import events, finance, lifestyle, takeaways
from retiresim.fields import format_number, parse_number
from retiresim.accounts import AccountError, AccountStore
from retiresim.importer import import_file
from retiresim.presets import PRESETS, plan_from_json, plan_to_json
from retiresim.report import (build_html_report, format_currency, results_to_csv, yearly_csv,
                              yearly_table)
from retiresim.return_models import MODEL_NAMES, MarketAssumptions, SimulatedReturns
from retiresim.scenario import STRESS_TESTS, Plan, plan_problems, run_plan, simulate_returns
from retiresim.sequence_risk import sequence_risk_analysis
from retiresim.statistics import (compute_extended, depletion_curve,
                                  percentile_balance_over_time, percentile_real_balance_over_time,
                                  percentile_spending_over_time)
from retiresim.strategies import STRATEGY_NAMES
from retiresim.sweep import SweepPoint

DATA_PATH = Path(__file__).parent / "data" / "historical_returns.csv"

STRATEGY_LABELS = {
    "fixed_real": "Fixed amount, adjusted for inflation",
    "percent_of_balance": "Percentage of balance",
    "guardrails": "Guardrails (Guyton-Klinger)",
    "dynamic": "Dynamic with ceiling and floor",
}
MODEL_LABELS = {
    "historical_bootstrap": "Historical bootstrap",
    "gbm": "Geometric Brownian Motion (GBM)",
    "student_t": "Fat tails (Student-t)",
    "assumptions": "My own assumptions",
}
ANALYSIS_PATHS = 3000       # secondary analyses use fewer paths so the page stays fast
TARGET_SUCCESS = 0.90

st.set_page_config(page_title="RetireSim", page_icon="\U0001F4C8", layout="wide")
st.markdown(ui.css(), unsafe_allow_html=True)

_HISTORIES: dict[str, object] = {}   # data registry so cached functions take a small token


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _default_data() -> DataInfo:
    return describe_default(load_historical_returns(DATA_PATH), DATA_PATH)


def current_data() -> DataInfo:
    """The data in use: an uploaded file if one is loaded, otherwise the bundled file."""
    info = st.session_state.get("uploaded_data") or _default_data()
    _HISTORIES[info.token] = info.history
    return info


# ---------------------------------------------------------------------------
# Cached heavy work (keyed by the Plan and the data token)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_run(plan: Plan, token: str):
    history = _HISTORIES[token]
    returns = simulate_returns(plan, history)
    result = run_plan(plan, history, returns)
    return result, returns, compute_extended(result, plan.legacy_target)


@st.cache_data(show_spinner=False)
def cached_success(plan: Plan, token: str):
    """Chance it lasts and median ending balance, with fewer paths for speed."""
    quick = plan.with_(n_paths=min(plan.n_paths, ANALYSIS_PATHS))
    stats = compute_extended(run_plan(quick, _HISTORIES[token]))
    return stats.success_probability, stats.ending_real_percentiles[50]


@st.cache_data(show_spinner=False)
def cached_strategies(plan: Plan, token: str):
    out = analysis.compare_strategies(plan.with_(n_paths=min(plan.n_paths, ANALYSIS_PATHS)),
                                      _HISTORIES[token])
    return {k: (depletion_curve(v[0]), v[1]) for k, v in out.items()}


@st.cache_data(show_spinner=False)
def cached_sensitivity(plan: Plan, token: str):
    return analysis.sensitivity(plan.with_(n_paths=min(plan.n_paths, ANALYSIS_PATHS)), _HISTORIES[token])


@st.cache_data(show_spinner=False)
def cached_frontier(plan: Plan, token: str):
    return analysis.allocation_frontier(plan.with_(n_paths=min(plan.n_paths, ANALYSIS_PATHS)),
                                        _HISTORIES[token])


@st.cache_data(show_spinner=False)
def cached_max_spending(plan: Plan, token: str, target: float):
    return analysis.max_sustainable_spending(
        plan.with_(n_paths=min(plan.n_paths, ANALYSIS_PATHS)), _HISTORIES[token], target)


@st.cache_data(show_spinner=False)
def cached_sweep(plan: Plan, token: str, amounts: tuple):
    probs = analysis.spending_sweep(plan.with_(n_paths=min(plan.n_paths, ANALYSIS_PATHS)),
                                    _HISTORIES[token], amounts)
    return [SweepPoint(a, p) for a, p in zip(amounts, probs)]


@st.cache_data(show_spinner=False)
def cached_backtest(plan: Plan, token: str):
    return run_backtest(plan, _HISTORIES[token])


@st.cache_data(show_spinner=False)
def cached_model_comparison(plan: Plan, token: str):
    """FR9: the same plan under each return model."""
    rows = []
    for name in ("historical_bootstrap", "gbm", "student_t"):
        variant = plan.with_(model=name, model_params=(), n_paths=min(plan.n_paths, ANALYSIS_PATHS))
        result = run_plan(variant, _HISTORIES[token])
        stats = compute_extended(result)
        rows.append({
            "Model": MODEL_LABELS[name],
            "Chance it lasts": f"{stats.success_probability * 100:.1f}%",
            "10th percentile ending": format_currency(stats.ending_real_percentiles[10]),
            "Median ending": format_currency(stats.ending_real_percentiles[50]),
            "90th percentile ending": format_currency(stats.ending_real_percentiles[90]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Accounts (optional: guests can use everything)
# ---------------------------------------------------------------------------
@st.cache_resource
def account_store() -> AccountStore:
    return AccountStore()


def current_user() -> dict | None:
    return st.session_state.get("user")


def _say(message: str, kind: str = "info") -> None:
    st.session_state["acct_msg"] = (message, kind)


def sign_up(username: str, password: str, confirm: str, display_name: str) -> bool:
    if password != confirm:
        _say("The two passwords do not match.", "warn")
        return False
    try:
        name = account_store().create_account(username, password, display_name)
        st.session_state["user"] = account_store().sign_in(name, password)
    except AccountError as exc:
        _say(str(exc), "warn")
        return False
    _say(f"Welcome, {st.session_state['user']['name']}. Your account is ready.")
    return True


def sign_in(username: str, password: str) -> bool:
    try:
        st.session_state["user"] = account_store().sign_in(username, password)
    except AccountError as exc:
        _say(str(exc), "warn")
        return False
    _say(f"Signed in as {st.session_state['user']['name']}.")
    return True


def sign_out() -> None:
    for key in ("user", "plan_save_name", "plan_pick"):
        st.session_state.pop(key, None)
    _say("You are signed out. Your saved plans are kept for next time.")


def save_current_plan() -> None:
    user = current_user()
    if not user:
        return
    try:
        name = st.session_state.get("plan_save_name", "")
        account_store().save_plan(user["username"], name, plan_to_json(st.session_state["committed_plan"]))
        st.session_state["plan_pick"] = name.strip()
        _say(f"Saved \u201c{name.strip()}\u201d.")
    except AccountError as exc:
        _say(str(exc), "warn")


def open_saved_plan() -> None:
    user, name = current_user(), st.session_state.get("plan_pick")
    if not user or not name:
        return
    try:
        apply_plan(plan_from_json(account_store().load_plan(user["username"], name)))
        _say(f"Opened \u201c{name}\u201d.")
    except (AccountError, ValueError) as exc:
        _say(str(exc), "warn")


def delete_saved_plan() -> None:
    user, name = current_user(), st.session_state.get("plan_pick")
    if user and name:
        account_store().delete_plan(user["username"], name)
        st.session_state.pop("plan_pick", None)
        _say(f"Deleted \u201c{name}\u201d.")


def account_box() -> None:
    user = current_user()
    if user:
        st.markdown(ui.signed_in_card(user["name"], user["username"]), unsafe_allow_html=True)
        saved = account_store().list_plans(user["username"])
        with st.expander("My saved plans", expanded=bool(saved)):
            st.text_input("Name for this plan", key="plan_save_name", placeholder="For example: Retire at 62")
            st.button("Save the plan shown now", on_click=save_current_plan, key="b_plan_save")
            if saved:
                st.selectbox("Saved plans", saved, key="plan_pick")
                c1, c2 = st.columns(2)
                c1.button("Open", on_click=open_saved_plan, key="b_plan_open")
                c2.button("Delete", on_click=delete_saved_plan, key="b_plan_delete")
            else:
                st.caption("Nothing saved yet. Name a plan and save it to see it here.")
        st.button("Sign out", on_click=sign_out, key="b_signout")
    else:
        with st.expander("Sign in or create an account"):
            mode = st.radio("I want to", ["Sign in", "Create an account"], horizontal=True, key="auth_mode")
            creating = mode == "Create an account"
            with st.form("auth_form", clear_on_submit=False):
                username = st.text_input("Username", key="auth_user")
                if creating:
                    display = st.text_input("Your name (optional)", key="auth_display")
                password = st.text_input("Password", type="password", key="auth_pass")
                if creating:
                    confirm = st.text_input("Type the password again", type="password", key="auth_confirm")
                go = st.form_submit_button("Create account" if creating else "Sign in")
            if go:
                done = (sign_up(username, password, confirm, display) if creating
                        else sign_in(username, password))
                if done:
                    st.rerun()
            st.caption("Accounts are optional. Use a password you do not use anywhere else.")
    message = st.session_state.pop("acct_msg", None)
    if message:
        st.markdown(ui.note(*message), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar: defaults, presets, and building a Plan from the widgets
# ---------------------------------------------------------------------------
def _percent(x: float) -> float:
    return round(x * 100, 4)


def plan_to_widgets(plan: Plan) -> dict:
    """The session_state values that make the sidebar show `plan`."""
    income = {s.name: s for s in plan.income_streams}
    ss, pension = income.get("Social Security"), income.get("Pension")
    lump = plan.lump_sums[0] if plan.lump_sums else None
    other = income.get("Other income")
    mortgage = next((p for p in plan.payments if p.name == "Mortgage"), None)
    t = plan.taxes
    return {
        "w_balance": float(plan.starting_balance), "w_spend": float(plan.annual_spending),
        "w_years": int(plan.n_years), "w_acc": int(plan.accumulation_years),
        "w_contrib": float(plan.annual_contribution), "w_cgrowth": _percent(plan.contribution_growth),
        "w_match": float(plan.annual_match),
        "w_pause_on": plan.pause_years > 0, "w_pause_start": int(plan.pause_start),
        "w_pause_years": int(plan.pause_years) if plan.pause_years else 5,
        "w_pause_keep": int(round(plan.pause_keep * 100)),
        "w_stocks": int(round(plan.stock_allocation * 100)),
        "w_glide": plan.glide_end_allocation is not None,
        "w_glide_end": int(round((plan.glide_end_allocation or plan.stock_allocation) * 100)),
        "w_fee": _percent(plan.annual_fee), "w_strategy": STRATEGY_LABELS[plan.strategy],
        "w_model": MODEL_LABELS[plan.model], "w_paths": int(plan.n_paths), "w_seed": int(plan.seed),
        "w_ss_on": ss is not None, "w_ss_start": int(ss.start_year) if ss else 5,
        "w_ss_amt": float(ss.annual_amount) if ss else 30_000.0,
        "w_pen_on": pension is not None, "w_pen_start": int(pension.start_year) if pension else 0,
        "w_pen_amt": float(pension.annual_amount) if pension else 20_000.0,
        "w_pen_cola": bool(pension.inflation_adjusted) if pension else False,
        "w_mort_on": mortgage is not None,
        "w_mort_pay": round(mortgage.annual_amount / 12, 2) if mortgage else 1_500.0,
        "w_mort_years": int(mortgage.end_year - mortgage.start_year) if mortgage else 15,
        "w_oth_on": other is not None, "w_oth_start": int(other.start_year) if other else 0,
        "w_oth_end": int(other.end_year) if other and other.end_year is not None else 10,
        "w_oth_amt": float(other.annual_amount) if other else 12_000.0,
        "w_oth_cola": bool(other.inflation_adjusted) if other else True,
        "w_lump_on": lump is not None, "w_lump_year": int(lump.year) if lump else 5,
        "w_lump_amt": float(lump.amount) if lump else 25_000.0,
        "w_pretax": int(round(t.pretax_share * 100)), "w_roth": int(round(t.roth_share * 100)),
        "w_pretax_rate": _percent(t.pretax_rate), "w_cg_rate": _percent(t.capital_gains_rate),
        "w_stress_crash": "crash" in plan.stress, "w_stress_stag": "stagflation" in plan.stress,
        "w_inc_rate": _percent(t.income_tax_rate), "w_haircut": _percent(plan.return_adjustment),
        "w_legacy": float(plan.legacy_target),
    }


def num_input(box, label, min_value=None, max_value=None, value=None, step=None, key=None, help=None,
              label_visibility="visible"):
    """A number field built from a plain text box (see retiresim/fields.py).

    With a key, the number lives in session_state[key] so presets and
    calculators can set it. Without one, the field keeps its own state.
    """
    integer = isinstance(min_value, int) and not isinstance(min_value, bool) and not isinstance(step, float) \
        and not isinstance(value, float)
    ss = st.session_state
    tkey = f"{key or label}__text"
    if key is None:
        if value is None:
            value = min_value if min_value is not None else 0
        if tkey not in ss:
            ss[tkey] = format_number(value, integer)
        current = value
    else:
        current = ss.get(key, value if value is not None else (min_value or 0))
        if ss.get(f"{key}__shown") != current or tkey not in ss:
            ss[tkey] = format_number(current, integer)
            ss[f"{key}__shown"] = current
    typed = box.text_input(label, key=tkey, help=help, label_visibility=label_visibility)
    number, problem = parse_number(typed, integer, min_value, max_value)
    if problem:
        box.markdown(ui.field_error(problem), unsafe_allow_html=True)
        return current
    if key is not None:
        ss[key] = number
        ss[f"{key}__shown"] = number
    return number


def apply_plan(plan: Plan) -> None:
    for key, value in plan_to_widgets(plan).items():
        st.session_state[key] = value
    st.session_state["committed_plan"] = plan


def on_preset_change() -> None:
    choice = st.session_state.get("preset_choice")
    if choice in PRESETS:
        apply_plan(PRESETS[choice])


def widgets_to_plan() -> Plan:
    s = st.session_state
    strategy = next(k for k, v in STRATEGY_LABELS.items() if v == s["w_strategy"])
    model = next(k for k, v in MODEL_LABELS.items() if v == s["w_model"])
    stocks = s["w_stocks"] / 100
    income = []
    if s["w_ss_on"]:
        income.append(IncomeStream("Social Security", int(s["w_ss_start"]), float(s["w_ss_amt"]), True))
    if s["w_pen_on"]:
        income.append(IncomeStream("Pension", int(s["w_pen_start"]), float(s["w_pen_amt"]),
                                   bool(s["w_pen_cola"])))
    if s["w_oth_on"]:
        income.append(IncomeStream("Other income", int(s["w_oth_start"]), float(s["w_oth_amt"]),
                                   bool(s["w_oth_cola"]), end_year=int(s["w_oth_end"])))
    payments = ((FixedPayment("Mortgage", float(s["w_mort_pay"]) * 12, 0, int(s["w_mort_years"])),)
                if s["w_mort_on"] else ())
    lumps = ((LumpSum("One-time expense", int(s["w_lump_year"]), float(s["w_lump_amt"])),)
             if s["w_lump_on"] else ())
    pretax, roth = s["w_pretax"] / 100, s["w_roth"] / 100
    taxes = TaxProfile(pretax_share=pretax, roth_share=roth,
                       taxable_share=round(max(0.0, 1.0 - pretax - roth), 6),
                       pretax_rate=s["w_pretax_rate"] / 100, capital_gains_rate=s["w_cg_rate"] / 100,
                       income_tax_rate=s["w_inc_rate"] / 100)
    model_params = ()
    if model == "assumptions":
        a = MarketAssumptions(
            stock_mean=s["w_a_stock"] / 100, stock_std=s["w_a_stock_sd"] / 100,
            bond_mean=s["w_a_bond"] / 100, bond_std=s["w_a_bond_sd"] / 100,
            correlation=s["w_a_corr"], inflation_mean=s["w_a_infl"] / 100,
            inflation_std=s["w_a_infl_sd"] / 100)
        model_params = (("assumptions", a), ("fat_tails", bool(s["w_a_fat"])))
    elif model == "historical_bootstrap":
        model_params = (("block_size", int(s["w_block"])),)
    elif model == "student_t":
        model_params = (("df", float(s["w_df"])),)
    strat_params = ()
    if strategy == "dynamic":
        strat_params = (("ceiling", s["w_ceiling"] / 100), ("floor", s["w_floor"] / 100),
                        ("percent", s["w_dyn_pct"] / 100))
    if strategy == "percent_of_balance":
        strat_params = (("percent", s["w_spend"] / s["w_balance"] if s["w_balance"] else 0.04),)
    return Plan(
        starting_balance=float(s["w_balance"]), annual_spending=float(s["w_spend"]),
        n_years=int(s["w_years"]), accumulation_years=int(s["w_acc"]),
        annual_contribution=float(s["w_contrib"]), contribution_growth=s["w_cgrowth"] / 100,
        annual_match=float(s["w_match"]),
        pause_start=int(s["w_pause_start"]) if s["w_pause_on"] else 0,
        pause_years=int(s["w_pause_years"]) if s["w_pause_on"] else 0,
        pause_keep=s["w_pause_keep"] / 100 if s["w_pause_on"] else 0.0,
        stock_allocation=stocks,
        glide_end_allocation=(s["w_glide_end"] / 100 if s["w_glide"] else None),
        annual_fee=s["w_fee"] / 100, strategy=strategy, strategy_params=strat_params,
        model=model, model_params=model_params, n_paths=int(s["w_paths"]), seed=int(s["w_seed"]),
        income_streams=tuple(income), lump_sums=lumps, payments=payments, taxes=taxes,
        return_adjustment=-s["w_haircut"] / 100, legacy_target=float(s["w_legacy"]),
        stress=tuple(n for n, on in (("crash", s["w_stress_crash"]), ("stagflation", s["w_stress_stag"])) if on))


def init_state() -> None:
    if "committed_plan" not in st.session_state:
        apply_plan(PRESETS["Just retired"])
        st.session_state.update({
            "w_a_stock": 5.5, "w_a_stock_sd": 17.0, "w_a_bond": 2.5, "w_a_bond_sd": 6.0,
            "w_a_corr": 0.1, "w_a_infl": 2.5, "w_a_infl_sd": 1.2, "w_a_fat": True,
            "w_block": 1, "w_df": 5.0, "w_ceiling": 5.0, "w_floor": 2.5, "w_dyn_pct": 5.0,
            "preset_choice": "Just retired"})


def sidebar(info: DataInfo) -> None:
    with st.sidebar:
        st.markdown(ui.brand(), unsafe_allow_html=True)
        account_box()
        st.selectbox("Start from an example", list(PRESETS), key="preset_choice",
                     on_change=on_preset_change)
        with st.form("plan_form", border=False):
            with st.expander("Savings and timeline", expanded=True):
                num_input(st, "Portfolio today ($)", min_value=0.0, step=25_000.0, key="w_balance")
                num_input(st, "First-year spending in retirement ($)", min_value=0.0, step=1_000.0,
                                key="w_spend", help="In today's dollars. It rises with inflation.")
                num_input(st, "Total years to simulate", min_value=1, max_value=70, key="w_years")
                num_input(st, "Of those, years still saving", min_value=0, max_value=69, key="w_acc",
                                help="Saving years come first. Withdrawals start after them.")
                num_input(st, "Yearly saving ($)", min_value=0.0, step=1_000.0, key="w_contrib")
                num_input(st, "Saving grows faster than inflation by (%)", min_value=0.0, max_value=10.0,
                                step=0.25, key="w_cgrowth", help="A raise each year that you put into savings.")
                num_input(st, "Employer match ($ a year)", min_value=0.0, step=250.0, key="w_match",
                                help="Free money from a workplace plan. The Calculators tab works it out from your pay.")
                st.checkbox("Pause or lower saving for a while", key="w_pause_on",
                            help="Childcare, buying a home, or a break from work.")
                num_input(st, "Pause starts in year", 0, 69, key="w_pause_start")
                num_input(st, "Pause lasts (years)", 1, 40, key="w_pause_years")
                st.slider("Share of saving kept during the pause (%)", 0, 100, key="w_pause_keep")

            with st.expander("Investments"):
                st.slider("Stocks (% of portfolio)", 0, 100, key="w_stocks")
                st.checkbox("Shift toward a different mix over time (glide path)", key="w_glide")
                st.slider("Stocks in the final year (%)", 0, 100, key="w_glide_end")
                num_input(st, "Yearly fees (%)", min_value=0.0, max_value=5.0, step=0.05, key="w_fee",
                                help="Fund expenses plus any advisor fee.")

            with st.expander("Income and expenses"):
                st.checkbox("Social Security", key="w_ss_on")
                num_input(st, "Starts in year", 0, 69, key="w_ss_start")
                num_input(st, "Yearly amount ($, today's dollars)", 0.0, step=1_000.0, key="w_ss_amt")
                st.checkbox("Pension", key="w_pen_on")
                num_input(st, "Pension starts in year", 0, 69, key="w_pen_start")
                num_input(st, "Pension yearly amount ($)", 0.0, step=1_000.0, key="w_pen_amt")
                st.checkbox("Pension rises with inflation", key="w_pen_cola")
                st.checkbox("Rental, part-time or other income", key="w_oth_on")
                num_input(st, "Other income starts in year", 0, 69, key="w_oth_start")
                num_input(st, "Other income ends in year", 0, 70, key="w_oth_end")
                num_input(st, "Other income yearly amount ($)", 0.0, step=1_000.0, key="w_oth_amt")
                st.checkbox("Other income rises with inflation", key="w_oth_cola")
                st.checkbox("Mortgage", key="w_mort_on", help="Counted on top of your spending. "
                            "Leave the mortgage out of your spending number if you use this.")
                num_input(st, "Monthly mortgage payment ($)", 0.0, step=50.0, key="w_mort_pay",
                                help="Principal and interest. Use the Calculators tab to work it out.")
                num_input(st, "Years until it is paid off", 0, 50, key="w_mort_years")
                st.checkbox("One-time expense", key="w_lump_on")
                num_input(st, "Expense in year", 0, 69, key="w_lump_year")
                num_input(st, "Expense amount ($, today's dollars)", 0.0, step=1_000.0, key="w_lump_amt")
                num_input(st, "Amount to leave behind ($, today's dollars)", 0.0, step=10_000.0,
                                key="w_legacy")

            with st.expander("Taxes"):
                st.slider("Pre-tax accounts, 401(k) or traditional IRA (%)", 0, 100, key="w_pretax")
                st.slider("Roth accounts (%)", 0, 100, key="w_roth",
                          help="Whatever is left is a regular taxable account.")
                num_input(st, "Tax rate on pre-tax withdrawals (%)", 0.0, 60.0, step=1.0, key="w_pretax_rate")
                num_input(st, "Capital gains rate (%)", 0.0, 60.0, step=1.0, key="w_cg_rate")
                num_input(st, "Tax rate on Social Security and pension (%)", 0.0, 60.0, step=1.0,
                                key="w_inc_rate")

            with st.expander("Stress tests"):
                st.caption("Add a bad stretch at the start of retirement and see if the plan survives.")
                st.checkbox(STRESS_TESTS["crash"], key="w_stress_crash")
                st.checkbox(STRESS_TESTS["stagflation"], key="w_stress_stag")

            with st.expander("Spending rule and market model"):
                st.selectbox("Strategy", list(STRATEGY_LABELS.values()), key="w_strategy")
                st.caption("Only for the Dynamic strategy:")
                num_input(st, "Raise at most (% a year)", 0.0, 20.0, step=0.5, key="w_ceiling")
                num_input(st, "Cut at most (% a year)", 0.0, 20.0, step=0.5, key="w_floor")
                num_input(st, "Target % of balance", 0.5, 20.0, step=0.25, key="w_dyn_pct")
                st.selectbox("Returns come from", list(MODEL_LABELS.values()), key="w_model")
                st.caption("Model settings. Each one applies only to the model named in it:")
                num_input(st, "Bootstrap: years per block", 1, 10, key="w_block",
                                help="Above 1 keeps runs of consecutive years together.")
                num_input(st, "Fat tails: degrees of freedom", 2.5, 30.0, step=0.5, key="w_df",
                                help="Lower means more extreme years.")
                num_input(st, "My assumption: stock return (%)", -10.0, 20.0, step=0.25, key="w_a_stock")
                num_input(st, "Stock volatility (%)", 0.0, 60.0, step=0.5, key="w_a_stock_sd")
                num_input(st, "Bond return (%)", -5.0, 15.0, step=0.25, key="w_a_bond")
                num_input(st, "Bond volatility (%)", 0.0, 30.0, step=0.5, key="w_a_bond_sd")
                num_input(st, "Stock and bond correlation", -1.0, 1.0, step=0.05, key="w_a_corr")
                num_input(st, "Inflation (%)", -2.0, 15.0, step=0.25, key="w_a_infl")
                num_input(st, "Inflation volatility (%)", 0.0, 10.0, step=0.25, key="w_a_infl_sd")
                st.checkbox("Use fat tails with my assumptions", key="w_a_fat")
                num_input(st, "Lower all market returns by (% a year)", -5.0, 5.0, step=0.25,
                                key="w_haircut", help="A quick way to ask what if returns disappoint.")
                st.select_slider("Simulations", options=[1000, 2000, 5000, 10000, 20000], key="w_paths")
                num_input(st, "Random seed", 0, 1_000_000, key="w_seed",
                                help="The same seed gives the same results every time.")
            submitted = st.form_submit_button("Run simulation")
        if submitted:
            try:
                plan = widgets_to_plan()
                plan.to_config()
                st.session_state["committed_plan"] = plan
                st.session_state.pop("plan_error", None)
            except ValueError as exc:
                st.session_state["plan_error"] = str(exc)

        with st.expander("Load or save a scenario"):
            st.download_button("Save this plan", plan_to_json(st.session_state["committed_plan"]),
                               "retiresim_plan.json", "application/json")
            up = st.file_uploader("Open a saved plan", type=["json"], key="plan_upload")
            if up is not None and st.session_state.get("plan_upload_name") != up.name:
                try:
                    apply_plan(plan_from_json(up.getvalue().decode("utf-8")))
                    st.session_state["plan_upload_name"] = up.name
                    st.rerun()
                except ValueError as exc:
                    st.session_state["plan_error"] = str(exc)

        with st.expander("Market data"):
            st.caption(info.label)
            data_up = st.file_uploader("Use your own history (.csv or .xlsx)", type=["csv", "xlsx"],
                                       key="data_upload")
            if data_up is not None and st.session_state.get("data_upload_name") != data_up.name:
                try:
                    clean, _report = import_file(data_up)
                    path_df = clean.to_csv(index=False)
                    import io
                    history = load_historical_returns(io.StringIO(path_df))
                    st.session_state["uploaded_data"] = describe_upload(history, data_up.name)
                    st.session_state["data_upload_name"] = data_up.name
                    st.rerun()
                except DataLoadError as exc:
                    st.session_state["plan_error"] = str(exc)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def show(fig) -> None:
    st.pyplot(fig)


def png_bytes(fig) -> bytes:
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor())
    return buf.getvalue()


def pin_baseline(label: str, real_bands, nominal_bands, success: float) -> None:
    st.session_state["baseline"] = {"label": label, "real": real_bands, "nominal": nominal_bands,
                                    "success": success}


def clear_baseline() -> None:
    st.session_state.pop("baseline", None)


def new_random_markets() -> None:
    import random
    seed = random.randint(1, 999_999)
    st.session_state["w_seed"] = seed
    st.session_state["committed_plan"] = st.session_state["committed_plan"].with_(seed=seed)


def view_overview(plan, result, returns, stats, info):
    o1, o2 = st.columns(2)
    with o1:
        mode = st.radio("Show dollars as", ["Today's dollars", "Future dollars"], horizontal=True,
                        key="dollars_mode",
                        help="Today's dollars show what the money will actually buy. "
                             "Future dollars are the bigger numbers on a future bank statement.")
    with o2:
        kind = st.radio("Ending balances as", ["Histogram", "Cumulative"], horizontal=True, key="hist_kind",
                        help="Cumulative shows the share of futures that end at or below each balance.")
    real = mode == "Today's dollars"
    bands = percentile_real_balance_over_time(result) if real else percentile_balance_over_time(result)
    base = st.session_state.get("baseline")
    ghost = (base["real"] if real else base["nominal"]) if base else None
    b1, b2, _spacer = st.columns([1, 1, 2])
    if base:
        b1.button("Clear pinned plan", on_click=clear_baseline, key="clear_base")
    else:
        b1.button("Pin this plan to compare", on_click=pin_baseline, key="pin_base",
                  args=(f"{format_currency(plan.annual_spending)} a year from {format_currency(plan.starting_balance)}",
                        percentile_real_balance_over_time(result), percentile_balance_over_time(result),
                        stats.success_probability),
                  help="Keeps this plan on the chart as dashed lines while you change the sidebar "
                       "and press Run, so you can see what each change does.")
    b2.button("New random markets", on_click=new_random_markets, key="new_seed",
              help="The same plan against a fresh set of simulated futures. Results should be close; "
                   "if they swing a lot, raise the number of simulations.")
    if base:
        st.markdown(ui.note(f"Pinned: {base['label']}. The dashed orange lines show it. "
                            f"It lasts in {base['success'] * 100:.0f}% of futures; this plan "
                            f"{stats.success_probability * 100:.0f}%."), unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        fan = charts.fan_chart(result, bands, "Portfolio balance over time ("
                               + ("today's dollars)" if real else "future dollars)"), baseline=ghost)
        show(fan)
        st.download_button("Download this chart (PNG)", png_bytes(fan), "retiresim_balance_chart.png",
                           "image/png", key="png_fan")
    with right:
        show(charts.histogram(result, real=real, cumulative=(kind == "Cumulative")))
    st.markdown(ui.heading("Ending balance",
                           "What is left after the last year, in today's dollars."), unsafe_allow_html=True)
    table = pd.DataFrame({"Percentile": [f"{p}th" for p in stats.ending_real_percentiles],
                          "Today's dollars": [format_currency(v) for v in stats.ending_real_percentiles.values()],
                          "Nominal dollars": [format_currency(stats.ending_nominal_percentiles[p])
                                              for p in stats.ending_real_percentiles]})
    st.dataframe(table, hide_index=True, width="stretch")
    if plan.legacy_target > 0:
        st.markdown(ui.note(f"{stats.legacy_probability * 100:.0f}% of futures leave at least "
                            f"{format_currency(plan.legacy_target)} (today's dollars)."), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download yearly data (CSV)", yearly_csv(result), "retiresim_yearly.csv", "text/csv")
    c2.download_button("Download percentile bands (CSV)",
                       results_to_csv(result, percentile_real_balance_over_time(result)),
                       "retiresim_percentiles.csv", "text/csv")
    c3.download_button("Download report (HTML)",
                       build_html_report(plan, stats, STRATEGY_LABELS[plan.strategy],
                                         MODEL_LABELS[plan.model], info.label),
                       "retiresim_report.html", "text/html")


def view_cashflow(plan, result, stats):
    acc = plan.accumulation_years
    years = np.arange(acc + 1, plan.n_years + 1)
    st.markdown(ui.heading("Where the spending comes from",
                           "A typical future, in today's dollars. Income covers part of spending; "
                           "the portfolio covers the rest."), unsafe_allow_html=True)
    med = lambda arr: np.median(result.real(arr), axis=0)[acc:]
    show(charts.cashflow_chart(years, med(result.spending), med(result.income),
                               med(result.withdrawals) * (1 - plan.taxes.withdrawal_tax_rate)))
    bands = percentile_spending_over_time(result)
    show(charts.spending_band_chart(years, {p: v[acc:] for p, v in bands.items()}))
    mortgage = next((p for p in plan.payments if p.name == "Mortgage"), None)
    if mortgage:
        st.markdown(ui.note(
            f"Mortgage payments of {format_currency(mortgage.annual_amount / 12)} a month are included in "
            f"spending until year {mortgage.end_year}. They stay the same in dollars, so they shrink in "
            "today's dollars as prices rise."), unsafe_allow_html=True)
    st.markdown(ui.stat_strip([
        ("Average yearly spending", format_currency(stats.average_real_spending), "today's dollars"),
        ("Lifetime taxes", format_currency(stats.total_taxes_real), "average, today's dollars"),
        ("Lifetime fees", format_currency(stats.total_fees_real), "average, today's dollars"),
        ("Unfunded spending", format_currency(stats.expected_shortfall_real),
         "average where money ran out"),
    ]), unsafe_allow_html=True)


def view_risk(plan, result, returns, token, stats):
    ending = result.real_balances[:, -1]
    floor = float(np.percentile(ending, 5))
    worst_tail = float(ending[ending <= floor].mean()) if (ending <= floor).any() else floor
    st.markdown(ui.stat_strip([
        ("Bad-luck floor", format_currency(floor), "only 1 in 20 futures ends lower, today's dollars"),
        ("Average of the worst 5%", format_currency(worst_tail), "ending balance, today's dollars"),
        ("Typical future", format_currency(float(np.median(ending))), "median ending balance"),
        ("Best 1 in 10", format_currency(float(np.percentile(ending, 90))), "90th percentile, today's dollars"),
    ]), unsafe_allow_html=True)
    st.markdown(ui.stat_strip([
        ("Average worst drop", f"{stats.average_max_drawdown * 100:.0f}%",
         "peak-to-trough, typical future"),
        ("Worst drop in any future", f"{stats.worst_max_drawdown * 100:.0f}%",
         "largest peak-to-trough fall"),
        ("Futures that ran out", f"{stats.n_failed:,}", f"of {stats.n_paths:,} simulated"),
        ("Median year money ran out",
         "none" if stats.median_depletion_year is None else f"year {stats.median_depletion_year:.0f}",
         "among futures that failed"),
    ]), unsafe_allow_html=True)
    st.markdown(ui.heading("How quickly money runs out",
                           "Share of futures with no money left by each year."), unsafe_allow_html=True)
    show(charts.depletion_chart(depletion_curve(result)))
    st.markdown(ui.heading("Bad starts matter most",
                           "Futures sorted by how the first years of retirement went."),
                unsafe_allow_html=True)
    early = st.slider("Years counted as the start", 2, min(10, plan.retirement_years), 5)
    acc = plan.accumulation_years
    retire = SimulatedReturns(returns.stock_returns[:, acc:], returns.bond_returns[:, acc:],
                              returns.inflation[:, acc:])
    groups = sequence_risk_analysis(result, retire, n_early_years=early, n_groups=4)
    show(charts.sequence_chart(groups))
    worst, best = groups[0], groups[-1]
    st.markdown(ui.note(
        f"When the first {early} years go worst, the money lasts in {worst.success_probability * 100:.0f}% "
        f"of futures. When they go best, {best.success_probability * 100:.0f}%. "
        "The order of returns matters as much as the average."), unsafe_allow_html=True)
    st.markdown(ui.heading("Compare return models",
                           "The same plan under three ways of generating markets."), unsafe_allow_html=True)
    st.dataframe(cached_model_comparison(plan, token), hide_index=True, width="stretch")


def view_strategies(plan, token):
    st.markdown(ui.heading("Four ways to spend",
                           "Each strategy faces the same simulated markets. Fixed spending is steady "
                           "but can run out; flexible rules survive longer by cutting spending in bad years."),
                unsafe_allow_html=True)
    results = cached_strategies(plan, token)
    show(charts.strategy_chart({STRATEGY_LABELS[k].split(" (")[0].split(",")[0]:
                                (v[1].success_probability, v[1].average_real_spending)
                                for k, v in results.items()}))
    rows = [{"Strategy": STRATEGY_LABELS[k], "Chance it lasts": f"{v[1].success_probability * 100:.0f}%",
             "Average yearly spending": format_currency(v[1].average_real_spending),
             "Median ending balance": format_currency(v[1].ending_real_percentiles[50])}
            for k, v in results.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    show(charts.depletion_chart(results[plan.strategy][0],
                                {STRATEGY_LABELS[k].split(" (")[0].split(",")[0]: v[0]
                                 for k, v in results.items() if k != plan.strategy and k != "percent_of_balance"}))


def view_whatif(plan, token):
    target = st.slider("Success level you want", 50, 99, int(TARGET_SUCCESS * 100)) / 100
    best = cached_max_spending(plan, token, target)
    st.markdown(ui.stat_strip([
        ("Most you can spend", format_currency(best), f"first year, for a {target * 100:.0f}% chance"),
        ("As a withdrawal rate", f"{best / plan.starting_balance * 100:.1f}%" if plan.starting_balance else "n/a",
         "of the starting portfolio"),
        ("Your plan", format_currency(plan.annual_spending),
         "more than the limit" if plan.annual_spending > best else "within the limit"),
        ("Difference", format_currency(abs(best - plan.annual_spending)), "per year"),
    ]), unsafe_allow_html=True)
    amounts = tuple(float(a) for a in np.linspace(max(1000.0, best * 0.5), best * 1.7 + 1000, 12).round(-2))
    show(charts.sweep_chart(cached_sweep(plan, token, amounts), target))
    st.markdown(ui.heading("What moves the result",
                           "Each input is changed on its own while everything else stays the same."),
                unsafe_allow_html=True)
    show(charts.tornado_chart(cached_sensitivity(plan, token)))
    alloc, probs = cached_frontier(plan, token)
    show(charts.frontier_chart(alloc, probs, plan.stock_allocation))


def view_history(plan, token):
    st.markdown(ui.heading("Replay real history",
                           "Each bar is someone who retired in that year with your plan, "
                           "using the actual returns that followed."), unsafe_allow_html=True)
    try:
        bt = cached_backtest(plan, token)
    except ValueError as exc:
        st.markdown(ui.note(str(exc), "warn"), unsafe_allow_html=True)
        return
    show(charts.backtest_chart(bt.start_years, bt.ending_real, bt.depleted))
    st.markdown(ui.note(
        f"{bt.success_rate * 100:.0f}% of {len(bt.start_years)} historical start years lasted the full "
        f"{plan.n_years} years. The weakest start was {bt.worst_start_year}. "
        "Windows overlap, so these are not independent results."), unsafe_allow_html=True)


def view_method(plan, info):
    st.markdown(ui.heading("Data in use"), unsafe_allow_html=True)
    kind = "warn" if info.is_placeholder else "info"
    detail = (" Results below are for demonstration only. Replace it with real history in the sidebar "
              "under Market data, or run scripts/import_market_data.py." if info.is_placeholder else "")
    st.markdown(ui.note(info.label + "." + detail, kind), unsafe_allow_html=True)
    h = info.history
    st.dataframe(pd.DataFrame({
        "": ["Stocks", "Bonds", "Inflation"],
        "Average": [f"{h.stock_returns.mean() * 100:.1f}%", f"{h.bond_returns.mean() * 100:.1f}%",
                    f"{h.inflation.mean() * 100:.1f}%"],
        "Volatility": [f"{h.stock_returns.std(ddof=1) * 100:.1f}%", f"{h.bond_returns.std(ddof=1) * 100:.1f}%",
                       f"{h.inflation.std(ddof=1) * 100:.1f}%"]}), hide_index=True, width="stretch")
    st.markdown(ui.heading("How it works"), unsafe_allow_html=True)
    st.markdown(
        "Each simulated future is a sequence of yearly stock, bond and inflation rates. "
        "Every year the model saves or spends, receives guaranteed income, pays taxes on withdrawals, "
        "grows the portfolio by that year's blended return, and subtracts fees. "
        "The chance it lasts is the share of futures where the balance never reaches zero, "
        "with a 95% Wilson confidence interval around it.\n\n"
        "- Spending and income are in today's dollars and rise with each future's own inflation.\n"
        "- Taxes use average rates by account type. They are a planning approximation, not a tax return.\n"
        "- Historical returns may overstate what comes next. Try lowering returns by one point.\n"
        "- This is an educational tool, not financial advice.")
    for note_text in plan_problems(plan):
        st.markdown(ui.note(note_text, "warn"), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Calculators (plain math, no simulation; they update as you type)
# ---------------------------------------------------------------------------
def _use_spending(amount: float) -> None:
    st.session_state["w_spend"] = float(round(amount))
    st.session_state["calc_applied"] = f"First-year spending set to {format_currency(amount)}. Press Run simulation."


def _use_mortgage(payment: float, years: int) -> None:
    st.session_state["w_mort_on"] = True
    st.session_state["w_mort_pay"] = float(round(payment, 2))
    st.session_state["w_mort_years"] = int(years)
    st.session_state["calc_applied"] = "Mortgage added to your plan. Press Run simulation."


def _use_habits(annual: float) -> None:
    st.session_state["w_contrib"] = float(round(st.session_state.get("w_contrib", 0.0) + annual))
    note = f"Added {format_currency(annual)} a year to your saving."
    if st.session_state.get("w_acc", 0) == 0:
        note += " Your plan has no saving years yet, so set 'years still saving' in the sidebar."
    st.session_state["calc_applied"] = note + " Press Run simulation."


def _use_match(own: float, match: float) -> None:
    st.session_state["w_contrib"] = float(round(own))
    st.session_state["w_match"] = float(round(match))
    st.session_state["calc_applied"] = ("Your saving and employer match are set. Make sure you have saving "
                                        "years in the sidebar, then press Run simulation.")


def _apply_event(kind: str) -> None:
    plan = st.session_state["committed_plan"]
    try:
        if kind == "life":
            new, msg = events.life_happens(plan), "A $15,000 expense now is in your plan."
        elif kind == "pause":
            new, msg = events.pause_saving(plan), "Saving is paused for the first 5 saving years."
        else:
            new, msg = events.part_time_work(plan), "Part-time work of $750 a month for 10 years is in your plan."
        apply_plan(new)
        st.session_state["calc_applied"] = msg + " The results above have been updated."
    except ValueError as exc:
        st.session_state["calc_applied"] = str(exc)


def calc_habits(plan):
    st.markdown(ui.heading("Everyday habits",
                           "Small things you do every week, invested instead. Tick the ones you would change."),
                unsafe_allow_html=True)
    g1, g2, g3 = st.columns(3)
    years = num_input(g1, "Years invested", min_value=1, max_value=60,
                            value=int(max(plan.accumulation_years, 30)), key="c_hab_years")
    rate = num_input(g2, "Expected return (% a year)", min_value=0.0, max_value=20.0, value=7.0,
                           step=0.25, key="c_hab_return")
    infl = num_input(g3, "Expected inflation (% a year)", min_value=0.0, max_value=15.0, value=2.5,
                           step=0.25, key="c_hab_infl")
    chosen, names, todays = 0.0, [], []
    for i, habit in enumerate(lifestyle.HABITS):
        a, b = st.columns([3, 1])
        on = a.checkbox(f"{habit.name} ({habit.detail})", value=i == 0, key=f"c_hab_on_{i}")
        amount = num_input(b, "$ a month", min_value=0.0, value=habit.monthly, step=5.0,
                                key=f"c_hab_amt_{i}", label_visibility="collapsed")
        if on:
            chosen += amount
            names.append(habit.name)
            todays.append(lifestyle.habit_result(amount, years, rate / 100, infl / 100)["todays"])
    total = lifestyle.habit_result(chosen, years, rate / 100, infl / 100)
    st.markdown(ui.stat_strip([
        ("Redirected each month", format_currency(chosen), f"{format_currency(chosen * 12)} a year"),
        ("Grows to", format_currency(total["future"]), f"in {years} years, future dollars"),
        ("In today's dollars", format_currency(total["todays"]), "what it could buy"),
        ("Extra retirement paycheck", format_currency(total["todays"] * takeaways.PAYCHECK_RATE / 12),
         "a month, at a 4% withdrawal rate"),
    ]), unsafe_allow_html=True)
    if names:
        show(charts.habit_chart(names, todays, "What each habit grows to (today's dollars)"))
    st.button("Add this to my yearly saving", on_click=_use_habits, args=(chosen * 12,), key="b_use_habits")


def calc_lifestyle(plan):
    st.markdown(ui.heading("Build your retirement lifestyle",
                           "Pick how you want to live. The program prices it each month."),
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    housing = a.selectbox("Housing", list(lifestyle.HOUSING), key="c_life_house",
                          help="; ".join(f"{k}: {v}" for k, v in lifestyle.HOUSING_NOTES.items()))
    car = b.radio("Transportation", list(lifestyle.TRANSPORT), key="c_life_car")
    dining = c.select_slider("Groceries and dining", options=list(lifestyle.DINING),
                             value="Some dining out", key="c_life_dining")
    d, e, f, g = st.columns(4)
    age = num_input(d, "Age when you retire", min_value=50, max_value=80, value=65, key="c_life_age")
    health = num_input(e, "Healthcare at 65 ($ a month)", min_value=0.0, value=650.0, step=25.0,
                            key="c_life_health", help="Medicare premiums, dental and vision, prescriptions, gym.")
    trips = f.slider("Trips a year", 0, 8, 2, key="c_life_trips")
    trip_cost = num_input(g, "Cost of a trip ($)", min_value=0.0, value=3_000.0, step=250.0, key="c_life_tripcost")
    leisure = num_input(st, "Everyday fun, hobbies, gifts ($ a month)", min_value=0.0, value=300.0, step=25.0,
                              key="c_life_leisure")
    budget = lifestyle.lifestyle_budget(housing, dining, car, lifestyle.healthcare_monthly(health, age),
                                        trips, trip_cost, leisure)
    annual = finance.budget_total(budget)
    st.dataframe(pd.DataFrame({"Category": list(budget), "Per month": [format_currency(v) for v in budget.values()],
                               "Per year": [format_currency(v * 12) for v in budget.values()],
                               "Share": [f"{v / sum(budget.values()) * 100:.0f}%" for v in budget.values()]}),
                 hide_index=True, width="stretch")
    st.markdown(ui.stat_strip([
        ("Per month", format_currency(sum(budget.values())), "this lifestyle"),
        ("Per year", format_currency(annual), "first-year spending"),
        ("Healthcare at 75", format_currency(lifestyle.healthcare_monthly(health, 75)), "a month, today's dollars"),
        ("Healthcare at 85", format_currency(lifestyle.healthcare_monthly(health, 85)), "rises faster than prices"),
    ]), unsafe_allow_html=True)
    st.button("Use this lifestyle as my first-year spending", on_click=_use_spending, args=(annual,),
              key="b_use_lifestyle")


def calc_prices(plan):
    st.markdown(ui.heading("What things will cost",
                           "Prices rise a little every year. Here is what today's everyday items cost later."),
                unsafe_allow_html=True)
    a, b = st.columns(2)
    years = num_input(a, "Years from now", min_value=1, max_value=60,
                           value=int(max(plan.accumulation_years, 30)), key="c_price_years")
    infl = num_input(b, "Inflation (% a year)", min_value=0.0, max_value=15.0, value=3.0, step=0.25,
                          key="c_price_infl")
    rows = lifestyle.price_table(infl / 100, years)
    st.dataframe(pd.DataFrame({"Item": [r[0] for r in rows],
                               "Today": [f"${r[1]:,.2f}" for r in rows],
                               f"In {years} years": [f"${r[2]:,.2f}" for r in rows]}),
                 hide_index=True, width="stretch")
    monthly_now = plan.annual_spending / 12
    st.markdown(ui.stat_strip([
        ("Prices rise by", f"{(finance.future_price(1, infl / 100, years) - 1) * 100:.0f}%", f"over {years} years"),
        ("Your spending then", format_currency(finance.future_price(monthly_now, infl / 100, years)),
         f"a month, to match today's {format_currency(monthly_now)}"),
        ("$1,000,000 then buys", format_currency(finance.todays_dollars(1_000_000, infl / 100, years)),
         "in today's dollars"),
    ]), unsafe_allow_html=True)


def calc_match(plan):
    st.markdown(ui.heading("Employer 401(k) match",
                           "Free money from a workplace plan. Enter your pay and the match your employer offers."),
                unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    pay = num_input(a, "Your yearly pay ($)", min_value=0.0, value=60_000.0, step=2_500.0, key="c_match_pay")
    own_pct = num_input(b, "You save (% of pay)", min_value=0.0, max_value=100.0, value=6.0, step=0.5,
                             key="c_match_own")
    rate = num_input(c, "Employer matches (%)", min_value=0.0, max_value=200.0, value=50.0, step=5.0,
                          key="c_match_rate")
    cap = num_input(d, "Match applies up to (% of pay)", min_value=0.0, max_value=100.0, value=6.0, step=0.5,
                         key="c_match_cap")
    own = pay * own_pct / 100
    match = finance.employer_match(pay, own, rate / 100, cap / 100)
    best = finance.employer_match(pay, pay * cap / 100, rate / 100, cap / 100)
    st.markdown(ui.stat_strip([
        ("You save", format_currency(own), "a year"),
        ("Employer adds", format_currency(match), "a year, free"),
        ("Most you can get", format_currency(best), f"by saving {cap:.0f}% of pay"),
        ("Instant return", f"{rate:.0f}%", "on the part that is matched"),
    ]), unsafe_allow_html=True)
    if own < pay * cap / 100 and best > match:
        st.markdown(ui.note(f"Saving {cap:.0f}% of pay would add {format_currency(best - match)} more "
                            "of free money each year.", "warn"), unsafe_allow_html=True)
    st.button("Use these in my plan", on_click=_use_match, args=(own, match), key="b_use_match")


def calc_curveballs(plan, token):
    st.markdown(ui.heading("Life events and curveballs",
                           "See how a plan holds up when life does not go in a straight line."),
                unsafe_allow_html=True)
    base, base_end = cached_success(plan, token)
    rows = [{"Event": "Your plan as it is", "Chance it lasts": f"{base * 100:.0f}%", "Change": "",
             "Median ending balance": format_currency(base_end)}]
    for label, variant in events.curveballs(plan):
        prob, end = cached_success(variant, token)
        rows.append({"Event": label, "Chance it lasts": f"{prob * 100:.0f}%",
                     "Change": f"{(prob - base) * 100:+.0f} points", "Median ending balance": format_currency(end)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.button("Life happens: $15,000 expense", on_click=_apply_event, args=("life",), key="b_ev_life")
    c2.button("Pause saving for 5 years", on_click=_apply_event, args=("pause",), key="b_ev_pause")
    c3.button("Add part-time work", on_click=_apply_event, args=("part",), key="b_ev_part")
    st.caption("A button puts the event into your plan and updates the results above. "
               "Pick an example plan in the sidebar to start over.")


def view_calculators(plan, token):
    st.markdown(ui.heading("Calculators",
                           "Everyday money math, done for you. Each one can send its answer into your plan; "
                           "then press Run simulation in the sidebar."), unsafe_allow_html=True)
    if st.session_state.get("calc_applied"):
        st.markdown(ui.note(st.session_state["calc_applied"]), unsafe_allow_html=True)

    calc_habits(plan)
    calc_lifestyle(plan)
    calc_prices(plan)
    calc_match(plan)
    calc_curveballs(plan, token)

    st.markdown(ui.heading("Or type your own monthly budget"), unsafe_allow_html=True)
    cols = st.columns(2)
    monthly = {}
    defaults = (1800, 450, 700, 600, 600, 400, 150, 300)
    for i, (name, default) in enumerate(zip(finance.BUDGET_CATEGORIES, defaults)):
        with cols[i % 2]:
            monthly[name] = num_input(st, f"{name} ($ a month)", min_value=0.0, value=float(default),
                                            step=25.0, key=f"c_budget_{i}")
    annual = finance.budget_total(monthly)
    st.markdown(ui.stat_strip([
        ("Per month", format_currency(sum(monthly.values())), "all categories"),
        ("Per year", format_currency(annual), "what to use as spending"),
        ("Share of your portfolio", f"{annual / plan.starting_balance * 100:.1f}%" if plan.starting_balance else "n/a",
         "yearly withdrawal rate"),
        ("Housing share", f"{monthly[finance.BUDGET_CATEGORIES[0]] * 12 / annual * 100:.0f}%" if annual else "n/a",
         "of total spending"),
    ]), unsafe_allow_html=True)
    st.button("Use this as my first-year spending", on_click=_use_spending, args=(annual,), key="b_use_budget")

    st.markdown(ui.heading("Mortgage",
                           "Enter what you owe and the program works out the payment and the total interest."),
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    balance = num_input(c1, "Amount owed ($)", min_value=0.0, value=250_000.0, step=5_000.0, key="c_mort_bal")
    rate = num_input(c2, "Interest rate (%)", min_value=0.0, max_value=30.0, value=6.5, step=0.125, key="c_mort_rate")
    years = num_input(c3, "Years left", min_value=0, max_value=50, value=25, key="c_mort_years")
    extra = num_input(c4, "Extra paid each month ($)", min_value=0.0, value=200.0, step=50.0, key="c_mort_extra")
    mortgage = finance.Mortgage(balance, rate / 100, years)
    months_x, interest_x = finance.balance_after_extra_payments(mortgage, extra)
    st.markdown(ui.stat_strip([
        ("Monthly payment", format_currency(mortgage.monthly_payment), "principal and interest"),
        ("Total interest", format_currency(mortgage.total_interest), f"over {years} years"),
        ("Total paid", format_currency(mortgage.monthly_payment * mortgage.n_months), "principal plus interest"),
        ("With the extra payment", f"{months_x / 12:.1f} years",
         f"saves {format_currency(max(mortgage.total_interest - interest_x, 0))} in interest"),
    ]), unsafe_allow_html=True)
    if mortgage.n_months:
        left, right = st.columns(2)
        with left:
            show(charts.mortgage_balance_chart(mortgage.yearly_balances()))
        with right:
            interest_y, principal_y = mortgage.yearly_interest_and_principal()
            show(charts.mortgage_split_chart(interest_y, principal_y))
    st.button("Use this mortgage in my plan", on_click=_use_mortgage,
              args=(mortgage.monthly_payment, years), key="b_use_mortgage")

    st.markdown(ui.heading("How much do I need, and how much should I save?",
                           "Works in today's dollars: the return used is after inflation."),
                unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    spend_goal = num_input(d1, "Yearly spending in retirement ($)", min_value=0.0,
                                 value=float(plan.annual_spending), step=1_000.0, key="c_goal_spend")
    other_income = num_input(d2, "Yearly Social Security and pension ($)", min_value=0.0, value=30_000.0,
                                   step=1_000.0, key="c_goal_income")
    swr = num_input(d3, "Withdrawal rate (%)", min_value=0.5, max_value=20.0, value=4.0, step=0.25,
                          key="c_goal_swr")
    nominal = num_input(d4, "Expected return (% a year)", min_value=-5.0, max_value=20.0, value=6.0, step=0.25,
                              key="c_goal_return")
    e1, e2, e3 = st.columns(3)
    have = num_input(e1, "Saved so far ($)", min_value=0.0, value=float(plan.starting_balance), step=10_000.0,
                           key="c_goal_have")
    left_years = num_input(e2, "Years until retirement", min_value=1, max_value=60, value=20, key="c_goal_years")
    infl = num_input(e3, "Expected inflation (%)", min_value=0.0, max_value=15.0, value=2.5, step=0.25,
                           key="c_goal_infl")
    target = finance.retirement_number(spend_goal, other_income, swr / 100)
    r_real = finance.real_return(nominal / 100, infl / 100)
    need_saving = finance.required_annual_saving(target, have, left_years, r_real)
    grown = finance.future_value(have, 0.0, left_years, r_real)
    st.markdown(ui.stat_strip([
        ("Retirement number", format_currency(target), f"{format_currency(max(spend_goal - other_income, 0))} "
         "a year from savings"),
        ("Your savings grow to", format_currency(grown), f"in {left_years} years, no new saving"),
        ("Save each year", format_currency(need_saving), "to reach the number"),
        ("Save each month", format_currency(need_saving / 12), "in today's dollars"),
    ]), unsafe_allow_html=True)
    if need_saving == 0:
        st.markdown(ui.note("Your current savings already grow past the retirement number at these assumptions."),
                    unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    init_state()
    try:
        info = current_data()
    except DataLoadError as exc:
        st.markdown(ui.note(f"Could not load the market data: {exc}", "bad"), unsafe_allow_html=True)
        return
    sidebar(info)
    st.components.v1.html(ui.live_format_html(), height=0)   # commas as you type
    user = current_user()
    st.markdown(ui.topbar(user["name"] if user else None), unsafe_allow_html=True)
    if st.session_state.get("plan_error"):
        st.markdown(ui.note(st.session_state["plan_error"], "bad"), unsafe_allow_html=True)
    plan = st.session_state["committed_plan"]
    if info.is_placeholder:
        st.markdown(ui.note("These results use placeholder sample data, not real market history. "
                            "Load real data under Market data in the sidebar.", "warn"), unsafe_allow_html=True)
    try:
        with st.spinner("Simulating..."):
            result, returns, stats = cached_run(plan, info.token)
    except ValueError as exc:
        st.markdown(ui.note(str(exc), "bad"), unsafe_allow_html=True)
        return
    st.markdown(ui.hero(stats.success_probability, plan.n_years, plan.n_paths), unsafe_allow_html=True)
    st.markdown(ui.stat_strip(ui.key_numbers(stats, plan)), unsafe_allow_html=True)
    for line in takeaways.build_takeaways(plan, result, returns):
        st.markdown(ui.note(line), unsafe_allow_html=True)
    tabs = st.tabs(["Overview", "Cash flow", "Risk", "Strategies", "What if", "History", "Calculators",
                    "Data and method"])
    with tabs[0]:
        view_overview(plan, result, returns, stats, info)
    with tabs[1]:
        view_cashflow(plan, result, stats)
    with tabs[2]:
        view_risk(plan, result, returns, info.token, stats)
    with tabs[3]:
        view_strategies(plan, info.token)
    with tabs[4]:
        view_whatif(plan, info.token)
    with tabs[5]:
        view_history(plan, info.token)
    with tabs[6]:
        view_calculators(plan, info.token)
    with tabs[7]:
        view_method(plan, info)


main()
