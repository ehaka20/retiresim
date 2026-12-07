from retiresim.datasource import describe_default, describe_upload
from tests.conftest import DATA_PATH


def test_bundled_data_is_real_and_credited(history):
    info = describe_default(history, DATA_PATH)
    assert not info.is_placeholder and "Damodaran" in info.label
    assert int(history.years[0]) == 1928 and int(history.years[-1]) >= 2025


def test_placeholder_note_is_flagged(history, tmp_path):
    (tmp_path / "SOURCE.txt").write_text("PLACEHOLDER: randomly generated.\n")
    info = describe_default(history, tmp_path / "historical_returns.csv")
    assert info.is_placeholder and "Placeholder" in info.label


def test_real_note_not_placeholder(history, tmp_path):
    (tmp_path / "SOURCE.txt").write_text("Imported from damodaran.xlsx: 98 years, 1928-2025.\n")
    info = describe_default(history, tmp_path / "historical_returns.csv")
    assert not info.is_placeholder and "damodaran" in info.label


def test_token_changes_with_data(history):
    a = describe_upload(history, "a.csv").token
    from dataclasses import replace
    changed = replace(history, stock_returns=history.stock_returns * 1.01)
    assert describe_upload(changed, "a.csv").token != a
