import numpy as np

from retiresim.engine import ScenarioConfig, SimulationResult
from retiresim.statistics import compute_summary, percentile_balance_over_time


def _make_result(balances: np.ndarray) -> SimulationResult:
    n_paths, n_cols = balances.shape
    n_years = n_cols - 1
    config = ScenarioConfig(
        starting_balance=float(balances[0, 0]), stock_allocation=0.5,
        n_years=n_years, n_paths=n_paths, seed=1)
    return SimulationResult(
        balances=balances,
        withdrawals=np.zeros((n_paths, n_years)),
        cumulative_inflation=np.ones((n_paths, n_years)),
        config=config,
    )


def test_success_probability_all_survive():
    balances = np.array([[100, 110, 120], [100, 105, 108]])
    result = _make_result(balances)
    summary = compute_summary(result)
    assert summary.success_probability == 1.0
    assert summary.n_failed == 0
    assert summary.median_depletion_year is None


def test_success_probability_mixed():
    balances = np.array([
        [100, 50, 0],     # fails at year 2
        [100, 110, 120],  # survives
    ])
    result = _make_result(balances)
    summary = compute_summary(result)
    assert summary.success_probability == 0.5
    assert summary.n_failed == 1
    assert summary.median_depletion_year == 2


def test_max_drawdown():
    # Goes up to 200, down to 100 (50% drawdown), back up to 150.
    balances = np.array([[100.0, 200.0, 100.0, 150.0]])
    result = _make_result(balances)
    summary = compute_summary(result)
    assert abs(summary.average_max_drawdown - 0.5) < 1e-9


def test_ending_percentiles_keys():
    balances = np.array([[100, 90], [100, 110], [100, 95]])
    result = _make_result(balances)
    summary = compute_summary(result, percentiles=(10, 50, 90))
    assert set(summary.ending_percentiles.keys()) == {10, 50, 90}


def test_percentile_balance_over_time_shape():
    balances = np.array([[100, 90, 80], [100, 110, 120], [100, 95, 105]])
    result = _make_result(balances)
    pct = percentile_balance_over_time(result, percentiles=(50,))
    assert pct[50].shape == (3,)


def test_success_mask_matches_success_probability():
    from retiresim.statistics import success_mask
    balances = np.array([
        [100, 50, 0],     # fails
        [100, 110, 120],  # survives
        [100, 90, 80],    # survives
        [100, 0, 0],      # fails
    ])
    result = _make_result(balances)
    mask = success_mask(result)
    assert list(mask) == [False, True, True, False]
    assert mask.mean() == compute_summary(result).success_probability
