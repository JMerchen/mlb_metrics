"""Can anything known beforehand say which WAY a stock will move during
the day? The day-trading list gives no direction, and this is why.

Two families of signal are tried on every stock-day since 2016, each
judged on the stock's move from open to close:

1. Known at the prior close: yesterday's move (open to close, and close
   to close), the last week's and month's, the year's, where yesterday
   closed in its range, and how heavy the trading was. For each, the
   tenth of stocks ranked highest is held against the tenth ranked
   lowest, every day.
2. Known at the open: how far the stock opened from yesterday's close,
   in units of its usual daily range. Trading against the gap ("fading"
   it) is the test.

Result on 2016-2026 (S&P 500 members, 1.3 million stock-days), in
hundredths of a percent:

- The best prior-close signal is yesterday's open-to-close move, and it
  points the other way: yesterday's biggest gainers trail its biggest
  losers by 4.6 the next day (t -2.2). That is 2.3 a side before costs,
  it has shrunk to under 1 since 2022, and nothing else clears t 2.
- Fading a gap of more than half a usual range made 3.6 a trade on
  average and won 51.4% of the time (t 4.3 by day): real on paper, but
  about what it costs to buy at the open and sell at the close, and it
  lost in four of the eleven years (2016, 2019, 2020 by 27, 2021).
  Among each day's 50 widest-ranging stocks - the kind the list picks -
  it made 15.6 a trade and was ahead in most years, but unevenly enough
  that the t by day is 0.9: a lead worth testing on minute-by-minute
  prices, not a finding.

Neither is enough to trade on, so the list's `lean` column says "none".

Usage:
  python scripts/backtest_daytrading_direction.py [--raw-dir data/raw/stocks]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, stock_data  # noqa: E402

SIGNALS = {
    "yesterday, open to close": "oc1",
    "yesterday, close to close": "cc1",
    "last 5 days": "ret5",
    "last 22 days": "ret22",
    "last year (skipping the last month)": "ret252",
    "where yesterday closed in its range": "clv1",
    "yesterday's volume against its month": "volsurp",
}


def table(prices):
    d = prices.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    by = d.groupby("symbol", sort=False)
    d["oc"] = d["close"] / d["open"] - 1
    prev = by["close"].shift(1)
    d["gap"] = d["open"] / prev - 1
    d["cc1"] = (d["close"] / prev - 1).groupby(d["symbol"]).shift(1)
    d["oc1"] = by["oc"].shift(1)
    d["ret5"] = by["close"].shift(1) / by["close"].shift(6) - 1
    d["ret22"] = by["close"].shift(1) / by["close"].shift(23) - 1
    d["ret252"] = by["close"].shift(23) / by["close"].shift(253) - 1
    spread = (d["high"] - d["low"]).replace(0, np.nan)
    d["clv1"] = ((d["close"] - d["low"]) / spread).groupby(d["symbol"]).shift(1)
    dollars = np.log(d["close"] * d["volume"])
    d["volsurp"] = dollars.groupby(d["symbol"]).shift(1) - dollars.groupby(d["symbol"]).transform(lambda s: s.shift(2).rolling(22, min_periods=11).mean())
    log_range = np.log(d["high"] / d["low"]).clip(lower=0.002)
    d["usual"] = log_range.groupby(d["symbol"]).transform(lambda s: s.shift(1).rolling(22, min_periods=11).mean())
    d["year"] = d["date"].dt.year
    return d[d["year"] >= 2016].dropna(subset=list(SIGNALS.values()) + ["gap", "usual"])


def top_minus_bottom(d, column):
    rank = d.groupby("date")[column].rank(pct=True)
    return (d[rank > 0.9].groupby("date")["oc"].mean() - d[rank <= 0.1].groupby("date")["oc"].mean()).dropna()


def t_stat(series):
    return series.mean() / series.std() * np.sqrt(len(series))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.STOCK_RAW_DATA_DIR)
    args = parser.parse_args()
    d = table(stock_data.load(os.path.join(args.raw_dir, "history.parquet")))
    print(f"{len(d):,} stock-days, {d['year'].min()}-{d['year'].max()}. Moves are open to close, in hundredths of a percent.\n")
    print("Known at the prior close: top tenth less bottom tenth, a day")
    for label, column in SIGNALS.items():
        spread = top_minus_bottom(d, column)
        print(f"  {label:<40} {spread.mean() * 1e4:+6.2f}   t {t_stat(spread):+5.2f}   since 2022 {spread[spread.index.year >= 2022].mean() * 1e4:+6.2f}")
    print("\nKnown at the open: trading against a gap of more than half the stock's usual range")
    d["wide_rank"] = d.groupby("date")["usual"].rank(ascending=False, method="first")
    faded = d[(d["gap"] / d["usual"]).abs() > 0.5].copy()
    faded["made"] = -np.sign(faded["gap"]) * faded["oc"]
    by_day = faded.groupby("date")["made"].mean()
    print(f"  {len(faded):,} trades, {faded['made'].mean() * 1e4:+.2f} a trade, won {(faded['made'] > 0).mean():.1%}, t by day {t_stat(by_day):+.2f}")
    print("  by year: " + ", ".join(f"{year} {value * 1e4:+.1f}" for year, value in faded.groupby("year")["made"].mean().items()))
    widest = faded[faded["wide_rank"] <= config.DAYTRADING_LIST_SIZE]
    by_day = widest.groupby("date")["made"].mean()
    print(f"  among each day's {config.DAYTRADING_LIST_SIZE} widest-ranging stocks: {len(widest):,} trades, {widest['made'].mean() * 1e4:+.2f} a trade, t by day {t_stat(by_day):+.2f}")
    print("  by year: " + ", ".join(f"{year} {value * 1e4:+.1f}" for year, value in widest.groupby("year")["made"].mean().items()))


if __name__ == "__main__":
    main()
