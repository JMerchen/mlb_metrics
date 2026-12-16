"""Buy at the open, then sell at a profit target or a stop, whichever the
price reaches first (or at the close if neither): every combination of
target and stop below, long only, on the five-minute bars of each day's
list 2019-2026 and of the random control stocks (scripts/backtest_intraday.py
fetches the bars and the sample).

When one five-minute bar reaches both the target and the stop, the bar
cannot say which came first. The main figure takes the stop (worse for
us); `net_if_target_first` takes the target, so the truth lies between.
A stop or target the price jumps past fills at the next bar's open.

Result (December 2026, 146,909 stock-days, net of 3 hundredths of a
percent each way): no combination made money, on the list or the control.
The list's stocks rose 2.41% above the open at some point on an average
day, and fell 2.36% below it at some point too. Where the target and stop
sit changes how often a trade wins and how big wins and losses are, not
the average: a +1% target with no stop won 72% of the time and lost 7.4
a trade; a +5% target won 50% and lost 0.2. The widest settings do what
holding to the close does.

Usage:
  python scripts/backtest_intraday_brackets.py [--bars-dir data/raw/stocks/bars5] [--sample data/backtest/intraday_sample.csv]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config  # noqa: E402

COST_EACH_WAY = 3e-4
FIXED = [0.01, 0.02, 0.03, 0.05, None]
SCALED = [0.25, 0.5, 0.75, 1.0]
NONE = 999


def wide(bars_dir, sample):
    """Every stock-day's 78 five-minute bars as rows of arrays."""
    keys, highs, lows, opens, closes = [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(bars_dir, "*.parquet"))):
        bars = pd.read_parquet(path)
        bars = bars[bars["slot"] < 78]
        key = bars["date"].astype(str) + "|" + bars["symbol"].astype(str)
        codes, unique = pd.factorize(key)
        grids = [np.full((len(unique), 78), np.nan) for _ in range(4)]
        for grid, column in zip(grids, ["high", "low", "open", "close"]):
            grid[codes, bars["slot"].to_numpy()] = bars[column].to_numpy()
        keep = ~np.isnan(grids[2][:, 0]) & (np.sum(~np.isnan(grids[2]), axis=1) >= 60)
        keys.append(np.asarray(unique)[keep])
        for store, grid in zip([highs, lows, opens, closes], grids):
            store.append(grid[keep])
    keys = np.concatenate(keys)
    meta = sample.assign(key=sample["for_date"] + "|" + sample["symbol"]).set_index("key").loc[keys]
    return np.vstack(highs), np.vstack(lows), np.vstack(opens), np.vstack(closes), meta


def first_bar(grid, level, above):
    """The first bar that reaches `level` (row by row), or NONE."""
    hit = np.where(np.isnan(grid), False, grid >= level[:, None] if above else grid <= level[:, None])
    return np.where(hit.any(axis=1), hit.argmax(axis=1), NONE)


def bracket(high, low, opens, closes, target, stop):
    """Each stock-day's return buying the first trade: (stop taken first
    when one bar reaches both, target taken first), before costs."""
    rows = np.arange(len(opens))
    entry = opens[:, 0]
    last = pd.DataFrame(closes).ffill(axis=1).to_numpy()[:, -1]
    up = entry * (1 + target) if target is not None else np.full(len(entry), np.inf)
    down = entry * (1 - stop) if stop is not None else np.full(len(entry), -np.inf)
    at_target = first_bar(high, up, True) if target is not None else np.full(len(entry), NONE)
    at_stop = first_bar(low, down, False) if stop is not None else np.full(len(entry), NONE)
    stop_fill = np.minimum(down, opens[rows, np.minimum(at_stop, 77)])
    target_fill = np.maximum(up, opens[rows, np.minimum(at_target, 77)])
    out = []
    for stop_wins_tie in (True, False):
        stopped = (at_stop < NONE) & ((at_stop <= at_target) if stop_wins_tie else (at_stop < at_target))
        exit = np.where(stopped, stop_fill, np.where(at_target < NONE, target_fill, last))
        out.append((exit / entry - 1, stopped, (at_target < NONE) & ~stopped))
    return out


def score(gross, days, stopped, targeted, other_gross):
    net = gross - 2 * COST_EACH_WAY
    by_day = pd.Series(net).groupby(days).sum()
    years = pd.Series(net).groupby(pd.Series(days).str[:4].to_numpy()).mean()
    return {"trades": int(len(net)), "target_hit": round(float(targeted.mean()) * 100, 1), "stop_hit": round(float(stopped.mean()) * 100, 1),
            "won": round(float((net > 0).mean()) * 100, 1), "net_bps": round(float(net.mean()) * 1e4, 1),
            "net_if_target_first_bps": round(float((other_gross - 2 * COST_EACH_WAY).mean()) * 1e4, 1),
            "t": round(float(by_day.mean() / by_day.std() * np.sqrt(len(by_day))), 2), "losing_years": int((years < 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bars-dir", default=os.path.join(config.STOCK_RAW_DATA_DIR, "bars5"))
    parser.add_argument("--sample", default="data/backtest/intraday_sample.csv")
    parser.add_argument("--out", default="data/backtest/intraday_brackets.json")
    args = parser.parse_args()
    sample = pd.read_csv(args.sample, dtype={"for_date": str, "symbol": str, "group": str})
    high, low, opens, closes, meta = wide(args.bars_dir, sample)
    entry = opens[:, 0]
    group, days, expected = meta["group"].to_numpy(), meta["for_date"].to_numpy(), meta["expected_range"].to_numpy()
    report = {"stock_days": int(len(entry)), "cost_each_way_bps": COST_EACH_WAY * 1e4, "groups": {}, "rules": []}
    for name in ["list", "control"]:
        mask = group == name
        report["groups"][name] = {"above_open_pct": round(float(np.mean(np.nanmax(high[mask], axis=1) / entry[mask] - 1)) * 100, 2),
                                  "below_open_pct": round(float(np.mean(1 - np.nanmin(low[mask], axis=1) / entry[mask])) * 100, 2)}
    rules = [(f"target {'none' if t is None else f'+{t:.0%}'}, stop {'none' if s is None else f'-{s:.0%}'}", t, s)
             for t in FIXED for s in FIXED if t is not None or s is not None]
    rules += [(f"target {a}x, stop {b}x the expected range", a * expected, b * expected) for a in SCALED for b in SCALED]
    print(f"{len(entry):,} stock-days. List: {report['groups']['list']['above_open_pct']}% above the open at some point on average, "
          f"{report['groups']['list']['below_open_pct']}% below it.")
    print(f"{'rule':<44}{'group':<9}{'target':>8}{'stop':>7}{'won':>7}{'net':>7}{'(tgt 1st)':>10}{'t':>7}{'losing':>8}")
    for label, target, stop in rules:
        (gross, stopped, targeted), (other, _, _) = bracket(high, low, opens, closes, target, stop)
        for name in ["list", "control"]:
            mask = group == name
            result = score(gross[mask], days[mask], stopped[mask], targeted[mask], other[mask])
            report["rules"].append({"rule": label, "group": name, **result})
            print(f"{label:<44}{name:<9}{result['target_hit']:>7.1f}%{result['stop_hit']:>6.1f}%{result['won']:>6.1f}%{result['net_bps']:>7.1f}"
                  f"{result['net_if_target_first_bps']:>10.1f}{result['t']:>7.2f}{result['losing_years']:>6} of 8")
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
