"""
data_loader.py

Loads and validates the historical annual returns CSV used by the return
models. Expected columns: year, stock_return, bond_return, inflation
(all returns as decimals, e.g. 0.10 for 10%).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["year", "stock_return", "bond_return", "inflation"]


class DataLoadError(Exception):
    """Raised when the historical returns file is missing or malformed."""


@dataclass
class HistoricalReturns:
    """Container for cleaned historical return data."""
    years: np.ndarray
    stock_returns: np.ndarray
    bond_returns: np.ndarray
    inflation: np.ndarray

    def __len__(self) -> int:
        return len(self.years)

    @property
    def stock_mean(self) -> float:
        return float(np.mean(self.stock_returns))

    @property
    def stock_std(self) -> float:
        return float(np.std(self.stock_returns, ddof=1))

    @property
    def bond_mean(self) -> float:
        return float(np.mean(self.bond_returns))

    @property
    def bond_std(self) -> float:
        return float(np.std(self.bond_returns, ddof=1))

    @property
    def inflation_mean(self) -> float:
        return float(np.mean(self.inflation))

    @property
    def stock_bond_correlation(self) -> float:
        if len(self.stock_returns) < 2:
            return 0.0
        return float(np.corrcoef(self.stock_returns, self.bond_returns)[0, 1])


def load_historical_returns(path) -> HistoricalReturns:
    """
    Reads and validates the historical returns CSV.

    Raises DataLoadError with a clear message if the file is missing,
    empty, has the wrong columns, or contains non-numeric / out-of-range
    values that can't be used in a simulation.
    """
    if not hasattr(path, "read"):          # a path; uploaded files are file-like
        path = Path(path)
        if not path.exists():
            raise DataLoadError(f"Historical returns file not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - pandas raises many types
        raise DataLoadError(f"Could not read {path} as a CSV: {exc}") from exc

    if df.empty:
        raise DataLoadError(f"{path} has no rows.")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataLoadError(
            f"{path} is missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Coerce to numeric; anything that fails becomes NaN so we can report it.
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_rows = df[df.isna().any(axis=1)]
    if not bad_rows.empty:
        bad_indices = ", ".join(str(i) for i in bad_rows.index[:10])
        raise DataLoadError(
            f"{path} has {len(bad_rows)} row(s) with missing or non-numeric "
            f"values (row index: {bad_indices}{'...' if len(bad_rows) > 10 else ''})."
        )

    # Sanity-check ranges. A return below -100% or above +300% in one year
    # is almost certainly bad data rather than a real market move.
    for col in ["stock_return", "bond_return", "inflation"]:
        out_of_range = df[(df[col] < -1.0) | (df[col] > 3.0)]
        if not out_of_range.empty:
            raise DataLoadError(
                f"{path} column '{col}' has values outside a plausible "
                f"range (-100% to +300%) at row(s): "
                f"{list(out_of_range.index[:10])}."
            )

    df = df.sort_values("year").reset_index(drop=True)

    return HistoricalReturns(
        years=df["year"].to_numpy(dtype=int),
        stock_returns=df["stock_return"].to_numpy(dtype=float),
        bond_returns=df["bond_return"].to_numpy(dtype=float),
        inflation=df["inflation"].to_numpy(dtype=float),
    )
