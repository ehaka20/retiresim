import sys
from pathlib import Path

# Make sure `import retiresim` works when pytest is run from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from retiresim.data_loader import load_historical_returns

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "historical_returns.csv"


@pytest.fixture(scope="session")
def history():
    return load_historical_returns(DATA_PATH)


@pytest.fixture(autouse=True)
def _private_account_db(tmp_path, monkeypatch):
    """Every test gets its own empty accounts file, never the real one."""
    monkeypatch.setenv("RETIRESIM_DB", str(tmp_path / "accounts.db"))
