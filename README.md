# RetireSim

RetireSim is a Monte Carlo retirement planner delivered as a Streamlit web
app. You describe a household's savings, spending, income, taxes and
investments; RetireSim simulates thousands of possible market futures and
reports the chance the money lasts, the range of outcomes, and what the
result is most sensitive to.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Run the tests with `pytest`.
A command-line version is also available:

```bash
python -m retiresim.cli --preset "Just retired"
python -m retiresim.cli my_plan.json --csv yearly.csv
```

## What it does

Inputs (sidebar): portfolio, a mortgage, rental or part-time income, spending, years to simulate, saving years and
contributions, stock/bond mix with an optional glide path, fees, spending
strategy, Social Security and pension income, one-time expenses, account
types and tax rates, return model, number of simulations, and a seed.

Calculators tab (updates as you type): a monthly budget builder that totals your yearly spending, a
mortgage calculator (payment, total interest, payoff chart, effect of extra payments), and a savings-goal
calculator (the portfolio you need and how much to save each year). Each can send its answer to your plan.

Everyday life features (Calculators tab): daily habits invested instead (coffee, takeout, subscriptions, a car
payment), a lifestyle builder that prices housing, food, healthcare (rising after 75), transportation and travel,
a table of what everyday items will cost at retirement, an employer 401(k) match calculator, and one-click life
events (a $15,000 expense, pausing saving for 5 years, part-time work) that show how each changes the chance the
money lasts. Plain-English sentences above the tabs state the retirement paycheck, how much came from you versus
growth, and the cost of waiting 5 years. The Overview has a switch between today's dollars and future dollars.

Accounts (optional): the sidebar has Sign in / Create an account. A signed-in person can save named plans, reopen
or delete them, and sign out. Passwords are stored only as salted PBKDF2-SHA256 hashes in a small SQLite file;
five wrong passwords in a row lock that account until the app restarts. On a free host the file can be reset when
the app restarts, so use "Save this plan" (download) for a permanent copy.

Return models: historical bootstrap (single years or blocks of consecutive
years), Geometric Brownian Motion, fat-tailed Student-t, and your own
forward-looking assumptions.

Spending strategies: fixed real amount, percentage of balance, Guyton-Klinger
guardrails, and dynamic spending with a ceiling and floor.

Results: probability of success with a 95% confidence interval, ending
balance percentiles in today's dollars and nominal dollars, a fan chart and
histogram, a "100 futures" summary, cash flow with taxes and fees,
depletion timing, sequence-of-returns risk, return model comparison,
strategy comparison, the maximum sustainable spending for a target success
level, a sensitivity (tornado) chart, an allocation chart, and a replay of
every real starting year in the data. Exports: yearly CSV, percentile CSV,
a printable HTML report, and a saved scenario (JSON).

## Real market data

`data/historical_returns.csv` holds real annual returns, 1928 to 2025, from Aswath Damodaran's
"Historical Returns on Stocks, Bonds and Bills" (NYU Stern): the S&P 500 including dividends,
the 10-year US Treasury bond, and yearly inflation. `data/SOURCE.txt` records where it came from.
To use different data (the app shows a placeholder notice if `SOURCE.txt` starts with PLACEHOLDER):

1. Download annual returns for US stocks, US bonds and inflation, for example
   Aswath Damodaran's "Historical Returns on Stocks, Bonds and Bills" or
   Robert Shiller's US stock market data.
2. Run `python scripts/import_market_data.py path/to/file.xlsx`, or use
   "Market data" in the app's sidebar to upload the file for one session.

The importer matches common column names, converts percentages to decimals,
and writes `data/SOURCE.txt` so the app stops showing the placeholder notice.

## Project layout

```
app.py                     Streamlit web app
retiresim/
  engine.py                vectorized yearly simulation (fees, taxes, income, saving)
  return_models.py         bootstrap, GBM, Student-t and user-assumption models
  strategies.py            four spending strategies
  scenario.py              Plan: the user-facing scenario and how it is run
  statistics.py            success, confidence interval, percentiles, depletion, shortfall
  analysis.py              maximum spending, sensitivity, allocation, strategy comparison
  backtest.py              rolling replay of historical start years
  sweep.py, sequence_risk.py   withdrawal sweep and bad-start analysis
  charts.py                matplotlib figures
  ui.py                    page styling and HTML components
  finance.py               mortgage, savings-goal, match and budget math
  lifestyle.py             habits, lifestyle budget, price translator
  takeaways.py             plain-English summary sentences
  events.py                one-click life events
  accounts.py              sign up, sign in, saved plans (SQLite)
  report.py                text, CSV and HTML output
  presets.py               example plans and scenario files
  data_loader.py, importer.py, datasource.py   loading and describing market data
  cli.py                   command-line runner
scripts/                   sample data generator and market data importer
tests/                     pytest suite, including a browser-free run of the whole app
```

## Notes and limits

Taxes use average rates by account type, not tax brackets or required
distributions. Social Security is a fixed starting amount, not a claiming
optimizer. Results describe simulated outcomes under stated assumptions and
are not financial advice.
