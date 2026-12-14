"""Downloads years of daily prices for every stock the day-trading page
watches, for testing its forecasts against the past
(src/mlb_metrics/stock_data.py). The file is large (tens of megabytes),
so it is for research branches, not for main: the "Stock price history"
job runs this and refuses to save to main.

Usage:
  python scripts/fetch_stock_history.py [--years 12] [--out-dir data/raw/stocks]
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, stock_data  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, default=12)
    parser.add_argument("--out-dir", default=config.STOCK_RAW_DATA_DIR)
    parser.add_argument("--limit", type=int, default=None, help="only the first N stocks (for a quick check)")
    parser.add_argument("--only-earnings", action="store_true", help="skip the prices; fetch only the dates of quarterly reports")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    universe = stock_data.read_universe()
    if args.limit:
        universe = universe.head(args.limit)
    if args.only_earnings:
        reports = stock_data.earnings_times(universe["symbol"])
        reports.to_csv(os.path.join(args.out_dir, "earnings.csv"), index=False)
        print(f"Wrote {len(reports):,} report dates for {reports['symbol'].nunique()} stocks.")
        return
    start = (pd.Timestamp.today().normalize() - pd.DateOffset(years=args.years)).strftime("%Y-%m-%d")
    print(f"Asking Yahoo for {len(universe)} stocks since {start}...")
    table = stock_data.download(universe["symbol"], start=start)
    got = table["symbol"].nunique()
    if got < 0.9 * len(universe):
        raise SystemExit(f"Only {got} of {len(universe)} stocks came back - not saving a history with holes in it.")
    universe.to_csv(os.path.join(args.out_dir, "universe.csv"), index=False)
    path = os.path.join(args.out_dir, "history.parquet")
    stock_data.save(table, path)
    print(f"Wrote {path}: {len(table):,} days of {got} stocks, {table['date'].min():%Y-%m-%d} to {table['date'].max():%Y-%m-%d}, "
          f"{os.path.getsize(path) / 1e6:.1f} MB.")


if __name__ == "__main__":
    main()
