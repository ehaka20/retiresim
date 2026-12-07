"""
Generates a PLACEHOLDER historical returns CSV so the project runs out of
the box. This is NOT real market data -- it is randomly generated using
mean/volatility figures that are roughly in the right ballpark for US
large-cap stocks, intermediate-term bonds, and inflation.

Before the project is submitted, replace data/historical_returns.csv with
a real dataset, for example:
  - Robert Shiller's data (US stocks, bonds, inflation, back to 1871)
    http://www.econ.yale.edu/~shiller/data.htm
  - Aswath Damodaran's historical returns spreadsheet (NYU Stern)
    https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html

Run with:  python scripts/generate_sample_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
START_YEAR = 1928
END_YEAR = 2023

# Rough historical ballpark figures (annual, nominal) -- NOT exact.
STOCK_MEAN, STOCK_STD = 0.10, 0.19
BOND_MEAN, BOND_STD = 0.05, 0.08
INFLATION_MEAN, INFLATION_STD = 0.03, 0.035
STOCK_BOND_CORR = -0.15  # bonds tend to cushion stock downturns, loosely


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = np.arange(START_YEAR, END_YEAR + 1)
    n = len(years)

    # Correlated stock/bond draws via Cholesky, same approach return_models.py uses.
    cov = np.array([
        [STOCK_STD ** 2, STOCK_BOND_CORR * STOCK_STD * BOND_STD],
        [STOCK_BOND_CORR * STOCK_STD * BOND_STD, BOND_STD ** 2],
    ])
    mean = np.array([STOCK_MEAN, BOND_MEAN])
    draws = rng.multivariate_normal(mean, cov, size=n)
    stock_returns = draws[:, 0]
    bond_returns = draws[:, 1]

    inflation = rng.normal(INFLATION_MEAN, INFLATION_STD, size=n)
    inflation = np.clip(inflation, -0.02, None)  # deflation is rare but allow slightly negative

    df = pd.DataFrame({
        "year": years,
        "stock_return": stock_returns.round(4),
        "bond_return": bond_returns.round(4),
        "inflation": inflation.round(4),
    })
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    df = generate()
    out_path = out_dir / "historical_returns.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
