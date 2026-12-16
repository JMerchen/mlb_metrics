"""Can a good day for the day-trading list be told in advance, so a
program trades only then?

Fourteen measures known by the open: the market's move yesterday (close
to close and open to close), over the last week and month, how jumpy it
has been (yesterday, the last week, and the week against the last three
months), how far stocks opened from their last close and how many opened
up, the turn of the month, and the day of the week. "The market" is the
503 stocks watched, equally weighted. Each is set against three of the
list's day results: buying the open and selling the close, the 15-minute
opening range breakout, and buying the open with a 3% target and 3% stop.

Then a model of all fourteen, fitted each year only on the years before
it (on the market's own open-to-close since 2015, which is longer than
the list's history), decides which days to trade.

Result (December 2026, 1,999 days 2019-2026):
- The model's picks did no better than the days it skipped: its
  forecasts ran the wrong way out of sample (correlation -0.08 with the
  market's open-to-close).
- One measure stood out: after the market fell from open to close, the
  list did better the next day (t -4.8 for buying the open). It does not
  hold up: in 2015-2018, which played no part in finding it, it was weak
  (t -0.8); most of it is 2020 and 2025, two turbulent years; it ran the
  other way in 2026; and for the 3%-target trade it made nothing.
- How the first 15 minutes went says a little about the breakout that
  follows (t 2.3), but the breakout lost money in every fifth of it.

Usage (needs the daily history from scripts/fetch_stock_history.py and
the five-minute bars and sample from scripts/backtest_intraday.py):
  python scripts/backtest_good_days.py [--raw-dir data/raw/stocks] [--bars-dir ...] [--sample ...]
"""

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlb_metrics import config, stock_data  # noqa: E402

FEATURES = ["ret1", "ret5", "ret22", "oc1", "vol1", "vol5", "vol_ratio", "gap", "gap_breadth", "month_turn", "dow0", "dow1", "dow3", "dow4"]
COSTS = 6e-4


def market_measures(prices):
    d = prices.sort_values(["symbol", "date"]).copy()
    by = d.groupby("symbol")
    prev = by["close"].shift(1)
    d["cc"], d["oc"], d["gap"] = d["close"] / prev - 1, d["close"] / d["open"] - 1, d["open"] / prev - 1
    d["lr"] = np.log(d["high"] / d["low"])
    m = d.groupby("date").agg(cc=("cc", "mean"), oc=("oc", "mean"), gap=("gap", "mean"), up=("gap", lambda x: (x > 0).mean()), lr=("lr", "median"))
    f = pd.DataFrame(index=m.index)
    f["ret1"] = m["cc"].shift(1)
    f["ret5"] = m["cc"].shift(1).rolling(5).sum()
    f["ret22"] = m["cc"].shift(1).rolling(22).sum()
    f["oc1"] = m["oc"].shift(1)
    f["vol1"] = np.log(m["lr"].shift(1))
    f["vol5"] = np.log(m["lr"].shift(1).rolling(5).mean())
    f["vol_ratio"] = f["vol5"] - np.log(m["lr"].shift(1).rolling(66).mean())
    f["gap"], f["gap_breadth"] = m["gap"], m["up"] - 0.5
    when = pd.Series(m.index, index=m.index)
    f["month_turn"] = ((when.dt.month != when.shift(-1).dt.month) | (when.dt.month != when.shift(1).dt.month) | (when.dt.month != when.shift(2).dt.month)).astype(float)
    for k in range(5):
        f[f"dow{k}"] = (when.dt.day_of_week == k).astype(float)
    f["market_oc"] = m["oc"]
    return f.dropna()


def _replay(args):
    import backtest_intraday

    sample, path = args
    bars = pd.read_parquet(path)
    bars["date"], bars["symbol"] = bars["date"].astype(str), bars["symbol"].astype(str)
    return backtest_intraday.replay(sample[sample["group"] == "list"], bars)


def list_days(bars_dir, sample):
    """Each day's average result a trade, net of costs, for the list."""
    import backtest_intraday_brackets as brackets

    files = sorted(os.path.join(bars_dir, f) for f in os.listdir(bars_dir) if f.endswith(".parquet"))
    with Pool(min(4, len(files))) as pool:
        trades = pd.concat(pool.map(_replay, [(sample, f) for f in files]), ignore_index=True)
    trades["net"] = trades["gross"] - COSTS
    days = pd.DataFrame({name: trades[trades["strategy"] == name].groupby("for_date")["net"].mean() for name in ["hold", "orb15"]})
    high, low, opens, closes, meta = brackets.wide(bars_dir, sample)
    (gross, _, _), _ = brackets.bracket(high, low, opens, closes, 0.03, 0.03)
    listed = meta["group"].to_numpy() == "list"
    days["bracket3"] = pd.Series(gross[listed] - COSTS).groupby(meta["for_date"].to_numpy()[listed]).mean()
    days["first15"] = pd.Series(closes[:, 2] / opens[:, 0] - 1).groupby(meta["for_date"].to_numpy()).mean()
    days.index = pd.to_datetime(days.index)
    return days


def _t_of_corr(r, n):
    return r * np.sqrt((n - 2) / (1 - r * r))


def walk_forward(f, first_year, last_year, lam=5.0):
    out = {}
    for year in range(first_year, last_year + 1):
        train, test = f[f.index.year < year], f[f.index.year == year]
        a = train[FEATURES].to_numpy()
        mu, sd = a.mean(0), a.std(0) + 1e-12
        z = (a - mu) / sd
        y = train["market_oc"].to_numpy()
        b = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - y.mean()))
        out.update(dict(zip(test.index, ((test[FEATURES].to_numpy() - mu) / sd) @ b + y.mean())))
    return pd.Series(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.STOCK_RAW_DATA_DIR)
    parser.add_argument("--bars-dir", default=os.path.join(config.STOCK_RAW_DATA_DIR, "bars5"))
    parser.add_argument("--sample", default="data/backtest/intraday_sample.csv")
    args = parser.parse_args()
    f = market_measures(stock_data.load(os.path.join(args.raw_dir, "history.parquet")))
    sample = pd.read_csv(args.sample, dtype={"for_date": str, "symbol": str, "group": str})
    x = f.join(list_days(args.bars_dir, sample), how="inner")
    strategies = ["hold", "orb15", "bracket3"]
    print(f"{len(x):,} days, {x.index.min():%Y-%m-%d} to {x.index.max():%Y-%m-%d}. Correlation of each measure with the day's result (t):")
    for name in FEATURES:
        cells = []
        for s in strategies:
            pair = x[[name, s]].dropna()
            r = pair.corr().iloc[0, 1]
            cells.append(f"{s} {r:+.3f} ({_t_of_corr(r, len(pair)):+.1f})")
        print(f"  {name:<12}" + "  ".join(cells))
    x["pred"] = walk_forward(f, x.index.year.min(), x.index.year.max())
    r = x[["pred", "market_oc"]].corr().iloc[0, 1]
    print(f"\nModel of all fourteen, each year fitted on the years before: correlation with the market's open-to-close {r:+.3f}")
    for s in strategies:
        go = x.loc[x["pred"] > 0, s].dropna()
        print(f"  {s:<9} trading only when it says up: {go.mean() * 1e4:+.1f} a trade on {len(go)} of {x[s].notna().sum()} days (t {go.mean() / go.std() * np.sqrt(len(go)):+.2f}); every day: {x[s].mean() * 1e4:+.1f}")
    print("\nAfter the market fell from open to close (oc1 < 0), next day, against after it rose:")
    early = f[(f.index.year >= 2015) & (f.index.year <= 2018)]
    r = early[["market_oc", "oc1"]].corr().iloc[0, 1]
    print(f"  the market, 2015-2018 (not used to find it): correlation {r:+.3f} (t {_t_of_corr(r, len(early)):+.1f})")
    for s in strategies:
        cells = " ".join(f"{y}:{(g.loc[g['oc1'] < 0, s].mean() - g.loc[g['oc1'] >= 0, s].mean()) * 1e4:+.0f}" for y, g in x.groupby(x.index.year))
        go = x.loc[x["oc1"] < 0, s]
        print(f"  {s:<9} by year, after down minus after up: {cells} | only after down days: {go.mean() * 1e4:+.1f} (t {go.mean() / go.std() * np.sqrt(len(go)):+.2f})")
    r = x[["first15", "orb15"]].corr().iloc[0, 1]
    fifths = x.groupby(pd.qcut(x["first15"], 5, labels=False))["orb15"].mean() * 1e4
    print(f"\nFirst 15 minutes against the breakout's day: correlation {r:+.3f} (t {_t_of_corr(r, len(x)):+.1f}); breakout a trade by fifth: {fifths.round(1).tolist()}")


if __name__ == "__main__":
    main()
