"""
importer.py

Turns a spreadsheet of real market history into the CSV RetireSim reads.
It is forgiving about column names and units, because the public datasets
(Aswath Damodaran's annual returns table, Robert Shiller's data) label
things differently:

  year       "year", "date"
  stocks     "stock_return", "stocks", "s&p 500", "sp500", "equity"
  bonds      "bond_return", "bonds", "10-year", "treasury", "t.bond"
  inflation  "inflation", "cpi"

Values given as percentages (7.5 rather than 0.075) are detected and
converted. Nothing is guessed silently: the report says what was matched.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from retiresim.data_loader import REQUIRED_COLUMNS, DataLoadError

ALIASES = {
    "year": ("year", "date", "period"),
    "stock_return": ("stock_return", "stocks", "stock", "s&p 500", "s&p500", "sp500",
                     "equity", "equities", "us stocks"),
    "bond_return": ("bond_return", "bonds", "bond", "10-year", "10 year", "treasury",
                    "t.bond", "t bond", "us bonds"),
    "inflation": ("inflation", "inflation rate", "cpi"),
}


@dataclass
class ImportReport:
    matched: dict[str, str]        # our column -> their column
    converted_from_percent: list[str]
    rows: int
    first_year: int
    last_year: int


def _find(columns, wanted):
    lowered = {str(c).strip().lower(): c for c in columns}
    for alias in ALIASES[wanted]:
        if alias in lowered:
            return lowered[alias]
    for key, original in lowered.items():           # partial match as a fallback
        if any(alias in key for alias in ALIASES[wanted]):
            return original
    return None


def import_returns(df: pd.DataFrame) -> tuple[pd.DataFrame, ImportReport]:
    """Returns (clean dataframe with the four required columns, a report)."""
    matched = {}
    for want in REQUIRED_COLUMNS:
        found = _find(df.columns, want)
        if found is None:
            raise DataLoadError(
                f"Could not find a column for '{want}'. Columns seen: "
                f"{', '.join(map(str, df.columns))}.")
        matched[want] = found
    out = pd.DataFrame({k: df[v] for k, v in matched.items()})
    for col in REQUIRED_COLUMNS:
        out[col] = pd.to_numeric(
            out[col].astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False),
            errors="coerce")
    out = out.dropna().reset_index(drop=True)
    if out.empty:
        raise DataLoadError("No complete rows were left after cleaning.")
    out["year"] = out["year"].astype(int)
    converted = []
    for col in ("stock_return", "bond_return", "inflation"):
        if out[col].abs().max() > 3.0:       # larger than +300% as a decimal: must be percent
            out[col] = out[col] / 100.0
            converted.append(col)
    out = out.sort_values("year").drop_duplicates("year").reset_index(drop=True)
    report = ImportReport(matched=matched, converted_from_percent=converted, rows=len(out),
                          first_year=int(out["year"].iloc[0]), last_year=int(out["year"].iloc[-1]))
    return out, report


def import_file(file_or_path) -> tuple[pd.DataFrame, ImportReport]:
    """Reads a .csv or .xlsx file (path or uploaded file) and cleans it."""
    name = str(getattr(file_or_path, "name", file_or_path)).lower()
    try:
        raw = pd.read_excel(file_or_path) if name.endswith((".xlsx", ".xls")) \
            else pd.read_csv(file_or_path)
    except Exception as exc:
        raise DataLoadError(f"Could not read the file: {exc}") from exc
    return import_returns(raw)
