import pandas as pd
import pytest

from retiresim.data_loader import DataLoadError, load_historical_returns


def test_loads_real_file(history):
    assert len(history) > 0
    assert history.stock_mean != 0


def test_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_historical_returns(tmp_path / "does_not_exist.csv")


def test_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"year": [2000, 2001], "stock_return": [0.1, 0.2]}).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="missing required column"):
        load_historical_returns(path)


def test_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame({"year": [], "stock_return": [], "bond_return": [], "inflation": []}).to_csv(
        path, index=False)
    with pytest.raises(DataLoadError, match="no rows"):
        load_historical_returns(path)


def test_non_numeric_value(tmp_path):
    path = tmp_path / "bad_value.csv"
    pd.DataFrame({
        "year": [2000, 2001],
        "stock_return": [0.1, "oops"],
        "bond_return": [0.05, 0.04],
        "inflation": [0.02, 0.03],
    }).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="missing or non-numeric"):
        load_historical_returns(path)


def test_out_of_range_value(tmp_path):
    path = tmp_path / "out_of_range.csv"
    pd.DataFrame({
        "year": [2000, 2001],
        "stock_return": [0.1, 5.0],  # 500% return in one year -- implausible
        "bond_return": [0.05, 0.04],
        "inflation": [0.02, 0.03],
    }).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="plausible range"):
        load_historical_returns(path)


def test_sorted_by_year(tmp_path):
    path = tmp_path / "unsorted.csv"
    pd.DataFrame({
        "year": [2001, 2000],
        "stock_return": [0.2, 0.1],
        "bond_return": [0.04, 0.05],
        "inflation": [0.03, 0.02],
    }).to_csv(path, index=False)
    result = load_historical_returns(path)
    assert list(result.years) == [2000, 2001]
