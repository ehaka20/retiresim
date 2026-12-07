"""
Converts a downloaded spreadsheet of annual returns into data/historical_returns.csv.

    python scripts/import_market_data.py path/to/downloaded.xlsx

Good sources (download the file yourself):
  Aswath Damodaran, "Historical Returns on Stocks, Bonds and Bills"
  Robert Shiller, "U.S. Stock Markets 1871-Present and CAPE Ratio"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retiresim.importer import import_file  # noqa: E402

DEST = Path(__file__).resolve().parent.parent / "data" / "historical_returns.csv"


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 1
    df, report = import_file(argv[1])
    df.to_csv(DEST, index=False)
    (DEST.parent / "SOURCE.txt").write_text(
        f"Imported from {Path(argv[1]).name}: {report.rows} years, "
        f"{report.first_year}-{report.last_year}.\n")
    print(f"Wrote {report.rows} years ({report.first_year}-{report.last_year}) to {DEST}")
    print("Matched columns:", report.matched)
    if report.converted_from_percent:
        print("Converted from percent:", ", ".join(report.converted_from_percent))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
