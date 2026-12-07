import numpy as np
import pytest

from retiresim.engine import ScenarioConfig, run_simulation
from retiresim.return_models import HistoricalBootstrapModel, SimulatedReturns
from retiresim.sequence_risk import early_cumulative_return, sequence_risk_analysis
from retiresim.strategies import FixedRealWithdrawal


def _per_path_flat_returns(path_returns, n_years):
    """Each path earns its own constant return every year."""
    col = np.array(path_returns, dtype=float).reshape(-1, 1)
    full = np.repeat(col, n_years, axis=1)
    return SimulatedReturns(
        stock_returns=full, bond_returns=full.copy(), inflation=np.zeros_like(full))


def test_early_cumulative_return_matches_compounding():
    sim = _per_path_flat_returns([0.10], n_years=10)
    early = early_cumulative_return(0.6, sim, n_early_years=5)
    np.testing.assert_allclose(early, [1.10 ** 5 - 1.0])


def test_early_cumulative_return_blends_stock_and_bond():
    sim = SimulatedReturns(
        stock_returns=np.full((1, 3), 0.10),
        bond_returns=np.full((1, 3), 0.00),
        inflation=np.zeros((1, 3)))
    early = early_cumulative_return(0.5, sim, n_early_years=3)
    np.testing.assert_allclose(early, [1.05 ** 3 - 1.0])


def test_groups_are_ordered_worst_to_best_with_known_outcomes():
    """Four paths with very different constant returns, $8k/yr withdrawn
    from $100k for 10 years. The -20% path must fail, the others survive."""
    n_years = 10
    config = ScenarioConfig(
        starting_balance=100_000.0, stock_allocation=0.5,
        n_years=n_years, n_paths=4, seed=1)
    sim = _per_path_flat_returns([0.20, -0.20, 0.0, 0.05], n_years)
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=8_000.0))

    groups = sequence_risk_analysis(result, sim, n_early_years=5, n_groups=4)

    assert [g.n_paths for g in groups] == [1, 1, 1, 1]
    early = [g.avg_early_return for g in groups]
    assert early == sorted(early)                       # worst start first
    assert [g.success_probability for g in groups] == [0.0, 1.0, 1.0, 1.0]
    assert groups[0].median_ending_balance == 0.0


def test_group_sizes_sum_to_total_paths(history):
    n_paths, n_years = 1003, 30   # deliberately not divisible by the group count
    config = ScenarioConfig(
        starting_balance=1_000_000.0, stock_allocation=0.6,
        n_years=n_years, n_paths=n_paths, seed=5)
    sim = HistoricalBootstrapModel(history).simulate(n_paths, n_years, np.random.default_rng(5))
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=40_000.0))

    groups = sequence_risk_analysis(result, sim, n_groups=4)
    assert sum(g.n_paths for g in groups) == n_paths
    assert len(groups) == 4


def test_bad_early_returns_hurt_success_on_real_data(history):
    """The whole point of sequence risk: a bad start should fail more often
    than a good start, even though paths come from the same distribution."""
    n_paths, n_years = 5000, 30
    config = ScenarioConfig(
        starting_balance=1_000_000.0, stock_allocation=0.6,
        n_years=n_years, n_paths=n_paths, seed=21)
    sim = HistoricalBootstrapModel(history).simulate(n_paths, n_years, np.random.default_rng(21))
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=50_000.0))

    groups = sequence_risk_analysis(result, sim, n_early_years=5, n_groups=4)
    assert groups[0].success_probability < groups[-1].success_probability


def test_group_labels_mark_best_and_worst():
    n_years = 5
    config = ScenarioConfig(
        starting_balance=1000.0, stock_allocation=0.5, n_years=n_years, n_paths=4, seed=1)
    sim = _per_path_flat_returns([0.0, 0.01, 0.02, 0.03], n_years)
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=0.0))
    groups = sequence_risk_analysis(result, sim, n_early_years=2, n_groups=4)
    assert "worst" in groups[0].label
    assert "best" in groups[-1].label


def test_invalid_arguments_raise():
    n_years = 5
    config = ScenarioConfig(
        starting_balance=1000.0, stock_allocation=0.5, n_years=n_years, n_paths=4, seed=1)
    sim = _per_path_flat_returns([0.0, 0.01, 0.02, 0.03], n_years)
    result = run_simulation(config, sim, FixedRealWithdrawal(annual_amount=0.0))
    with pytest.raises(ValueError):
        sequence_risk_analysis(result, sim, n_early_years=0)
    with pytest.raises(ValueError):
        sequence_risk_analysis(result, sim, n_early_years=n_years + 1)
    with pytest.raises(ValueError):
        sequence_risk_analysis(result, sim, n_groups=1)
    with pytest.raises(ValueError):
        sequence_risk_analysis(result, sim, n_groups=5)  # more groups than paths
