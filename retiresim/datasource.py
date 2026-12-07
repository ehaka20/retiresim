"""
datasource.py

Finds the historical data, says where it came from, and warns when it is
placeholder data. Kept out of the web page so it can be tested.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from retiresim.data_loader import HistoricalReturns


@dataclass
class DataInfo:
    history: HistoricalReturns
    label: str                  # short text for the page
    is_placeholder: bool
    token: str                  # identifies this exact data, for caching


def _token(history: HistoricalReturns) -> str:
    h = hashlib.sha1()
    for arr in (history.years, history.stock_returns, history.bond_returns, history.inflation):
        h.update(arr.tobytes())
    return h.hexdigest()[:12]


def describe_default(history: HistoricalReturns, data_path: Path) -> DataInfo:
    """Describes data/historical_returns.csv using the SOURCE.txt note beside it."""
    note_file = Path(data_path).parent / "SOURCE.txt"
    note = note_file.read_text().strip().splitlines()[0] if note_file.exists() else ""
    placeholder = note.upper().startswith("PLACEHOLDER") or not note
    span = f"{int(history.years[0])}-{int(history.years[-1])}"
    label = (f"Placeholder sample data, {span} (not real history)" if placeholder
             else f"{note.rstrip('.')}")
    return DataInfo(history, label, placeholder, _token(history))


def describe_upload(history: HistoricalReturns, filename: str) -> DataInfo:
    span = f"{int(history.years[0])}-{int(history.years[-1])}"
    return DataInfo(history, f"Your upload: {filename}, {span}", False, _token(history))
