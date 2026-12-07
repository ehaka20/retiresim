"""
cli.py

Run a saved scenario without the web page:

    python -m retiresim.cli plan.json
    python -m retiresim.cli --preset "Just retired" --data data/historical_returns.csv

Prints the headline numbers and, with --csv, writes the yearly table.
Useful for batch runs, checking results against the web app, and testing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from retiresim.data_loader import DataLoadError, load_historical_returns
from retiresim.presets import PRESETS, plan_from_json
from retiresim.report import format_currency, outlook_label, yearly_csv
from retiresim.scenario import Plan, plan_problems, run_plan
from retiresim.statistics import compute_extended

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "historical_returns.csv"


def summarize(plan: Plan, history) -> tuple[str, object]:
    result = run_plan(plan, history)
    s = compute_extended(result, plan.legacy_target)
    lo, hi = s.success_interval
    lines = [
        "RetireSim results",
        f"  Chance the money lasts {plan.n_years} years: {s.success_probability * 100:.1f}% "
        f"({outlook_label(s.success_probability)}), 95% range {lo * 100:.1f}% to {hi * 100:.1f}%",
        f"  Simulations: {s.n_paths:,}  Ran out: {s.n_failed:,}",
        f"  Median ending balance (today's dollars): {format_currency(s.ending_real_percentiles[50])}",
        f"  10th percentile ending balance: {format_currency(s.ending_real_percentiles[10])}",
        f"  Average yearly spending: {format_currency(s.average_real_spending)}",
        f"  Lifetime taxes: {format_currency(s.total_taxes_real)}   fees: {format_currency(s.total_fees_real)}",
    ]
    lines += [f"  Note: {n}" for n in plan_problems(plan)]
    return "\n".join(lines), result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a RetireSim scenario from the command line.")
    parser.add_argument("scenario", nargs="?", help="a scenario .json file saved from the web app")
    parser.add_argument("--preset", choices=list(PRESETS), help="use a built-in example instead")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="historical returns CSV")
    parser.add_argument("--paths", type=int, help="override the number of simulations")
    parser.add_argument("--csv", help="write the yearly table to this file")
    args = parser.parse_args(argv)

    try:
        if args.scenario:
            plan = plan_from_json(Path(args.scenario).read_text())
        elif args.preset:
            plan = PRESETS[args.preset]
        else:
            parser.error("give a scenario file or --preset")
        if args.paths:
            plan = plan.with_(n_paths=args.paths)
        history = load_historical_returns(args.data)
        text, result = summarize(plan, history)
    except (OSError, ValueError, DataLoadError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(text)
    if args.csv:
        Path(args.csv).write_text(yearly_csv(result))
        print(f"  Wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
