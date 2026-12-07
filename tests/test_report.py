import io

import numpy as np
import pandas as pd

from retiresim.engine import ScenarioConfig, run_simulation
from retiresim.report import build_summary_text, format_currency, outlook_label, results_to_csv
from retiresim.return_models import SimulatedReturns
from retiresim.statistics import compute_summary, percentile_balance_over_time
from retiresim.strategies import FixedRealWithdrawal


def _small_run(n_years=10, withdrawal=5_000.0):
    config = ScenarioConfig(
        starting_balance=100_000.0, stock_allocation=0.6,
        n_years=n_years, n_paths=20, seed=1)
    sim = SimulatedReturns(
        stock_returns=np.full((20, n_years), 0.05),
        bond_returns=np.full((20, n_years), 0.05),
        inflation=np.zeros((20, n_years)))
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=withdrawal))
    return config, result


def test_format_currency():
    assert format_currency(1234567.8) == "$1,234,568"
    assert format_currency(0) == "$0"


def test_outlook_label_thresholds():
    assert outlook_label(0.95) == "Strong"
    assert outlook_label(0.85) == "Strong"
    assert outlook_label(0.75) == "Moderate"
    assert outlook_label(0.70) == "Moderate"
    assert outlook_label(0.40) == "At risk"


def test_summary_text_contains_key_facts():
    config, result = _small_run()
    summary = compute_summary(result)
    text = build_summary_text(config, summary, "Historical bootstrap", "Fixed $5,000/yr")
    assert "100.0%" in text                 # every path survives at 5% return
    assert "Strong" in text
    assert "$100,000" in text
    assert "Historical bootstrap" in text
    assert "Median year of depletion" not in text   # nobody failed


def test_summary_text_mentions_depletion_when_paths_fail():
    config, result = _small_run(n_years=10, withdrawal=50_000.0)
    summary = compute_summary(result)
    text = build_summary_text(config, summary, "GBM", "Fixed $50,000/yr")
    assert "Median year of depletion" in text
    assert "At risk" in text


def test_results_csv_shape_and_columns():
    config, result = _small_run(n_years=10)
    pct = percentile_balance_over_time(result)
    csv_text = results_to_csv(result, pct)

    df = pd.read_csv(io.StringIO(csv_text))
    assert list(df.columns) == ["year", "p10", "p25", "p50", "p75", "p90"]
    assert len(df) == config.n_years + 1
    assert df["year"].iloc[0] == 0
    assert df["p50"].iloc[0] == 100_000.0
