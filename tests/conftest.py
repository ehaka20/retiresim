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
