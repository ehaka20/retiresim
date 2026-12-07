import numpy as np
import pytest

from retiresim.return_models import GBMModel, HistoricalBootstrapModel, get_model


def test_bootstrap_shape(history):
    model = HistoricalBootstrapModel(history)
    rng = np.random.default_rng(1)
    sim = model.simulate(n_paths=50, n_years=10, rng=rng)
    assert sim.stock_returns.shape == (50, 10)
    assert sim.bond_returns.shape == (50, 10)
    assert sim.inflation.shape == (50, 10)


def test_bootstrap_only_uses_real_values(history):
    model = HistoricalBootstrapModel(history)
    rng = np.random.default_rng(2)
    sim = model.simulate(n_paths=200, n_years=50, rng=rng)
    # Every simulated value must come from the real historical array.
    assert set(np.unique(sim.stock_returns)).issubset(set(history.stock_returns))


def test_bootstrap_mean_close_to_historical(history):
    model = HistoricalBootstrapModel(history)
    rng = np.random.default_rng(3)
    sim = model.simulate(n_paths=5000, n_years=30, rng=rng)
    # With enough draws, the sample mean should land close to the
    # historical mean (loose tolerance since it's still random).
    assert abs(sim.stock_returns.mean() - history.stock_mean) < 0.02
    assert abs(sim.stock_returns.std() - history.stock_std) < 0.03


def test_gbm_shape(history):
    model = GBMModel(history)
    rng = np.random.default_rng(4)
    sim = model.simulate(n_paths=50, n_years=10, rng=rng)
    assert sim.stock_returns.shape == (50, 10)


def test_gbm_mean_close_to_historical(history):
    model = GBMModel(history)
    rng = np.random.default_rng(5)
    sim = model.simulate(n_paths=20000, n_years=1, rng=rng)
    assert abs(sim.stock_returns.mean() - history.stock_mean) < 0.01


def test_reproducible_with_same_seed(history):
    model = HistoricalBootstrapModel(history)
    sim1 = model.simulate(n_paths=100, n_years=20, rng=np.random.default_rng(99))
    sim2 = model.simulate(n_paths=100, n_years=20, rng=np.random.default_rng(99))
    np.testing.assert_array_equal(sim1.stock_returns, sim2.stock_returns)


def test_different_seeds_differ(history):
    model = HistoricalBootstrapModel(history)
    sim1 = model.simulate(n_paths=100, n_years=20, rng=np.random.default_rng(1))
    sim2 = model.simulate(n_paths=100, n_years=20, rng=np.random.default_rng(2))
    assert not np.array_equal(sim1.stock_returns, sim2.stock_returns)


def test_get_model_factory(history):
    assert isinstance(get_model("historical_bootstrap", history), HistoricalBootstrapModel)
    assert isinstance(get_model("gbm", history), GBMModel)
    with pytest.raises(ValueError):
        get_model("not_a_real_model", history)
