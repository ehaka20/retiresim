import numpy as np
from matplotlib.figure import Figure

from retiresim.charts import fan_chart, histogram, sequence_chart, sweep_chart
from retiresim.engine import ScenarioConfig, run_simulation
from retiresim.return_models import HistoricalBootstrapModel
from retiresim.sequence_risk import sequence_risk_analysis
from retiresim.statistics import percentile_balance_over_time
from retiresim.strategies import FixedRealWithdrawal
from retiresim.sweep import SweepPoint


def _run(history, n_paths=300, n_years=20):
    config = ScenarioConfig(
        starting_balance=500_000.0, stock_allocation=0.6,
        n_years=n_years, n_paths=n_paths, seed=3)
    sim = HistoricalBootstrapModel(history).simulate(n_paths, n_years, np.random.default_rng(3))
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=25_000.0))
    return result, sim


def test_fan_chart_builds(history):
    result, _ = _run(history)
    fig = fan_chart(result, percentile_balance_over_time(result))
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert fig.axes[0].get_title(loc="left") == "Portfolio balance over time"


def test_histogram_builds(history):
    result, _ = _run(history)
    fig = histogram(result)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].patches) > 0   # bars were drawn


def test_sweep_chart_builds_with_and_without_target():
    points = [SweepPoint(20_000, 0.99), SweepPoint(40_000, 0.9), SweepPoint(60_000, 0.6)]
    plain = sweep_chart(points)
    with_target = sweep_chart(points, target_success=0.9)
    assert isinstance(plain, Figure) and isinstance(with_target, Figure)
    # The target version adds a legend entry for the dashed line.
    assert with_target.axes[0].get_legend() is not None
    assert plain.axes[0].get_legend() is None


def test_sequence_chart_builds(history):
    result, sim = _run(history)
    groups = sequence_risk_analysis(result, sim, n_early_years=5, n_groups=4)
    fig = sequence_chart(groups)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].patches) == 4   # one bar per group
