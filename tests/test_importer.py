import io

import pandas as pd
import pytest

from retiresim.data_loader import DataLoadError, load_historical_returns
from retiresim.importer import import_file, import_returns


def test_percent_columns_converted():
    df = pd.DataFrame({"Year": [2000, 2001], "S&P 500": [10.0, -5.0],
                       "T.Bond": ["4%", "5%"], "Inflation Rate": [2.0, 3.0]})
    out, rep = import_returns(df)
    assert out["stock_return"].tolist() == [0.10, -0.05]
    assert "stock_return" in rep.converted_from_percent
    assert rep.rows == 2 and rep.first_year == 2000


def test_missing_column_message():
    with pytest.raises(DataLoadError, match="inflation"):
        import_returns(pd.DataFrame({"year": [1], "stocks": [0.1], "bonds": [0.1]}))


def test_roundtrip_through_loader(tmp_path):
    csv = io.StringIO("date,stocks,bonds,cpi\n2000,0.1,0.04,0.02\n2001,-0.1,0.05,0.03\n")
    out, _ = import_file(csv)
    path = tmp_path / "h.csv"
    out.to_csv(path, index=False)
    assert len(load_historical_returns(path)) == 2


def test_loader_accepts_file_object():
    f = io.StringIO("year,stock_return,bond_return,inflation\n2000,0.1,0.04,0.02\n2001,0.0,0.05,0.03\n")
    assert len(load_historical_returns(f)) == 2
