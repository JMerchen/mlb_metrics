"""Replays long-only intraday strategies on five-minute bars of the
day-trading list's stocks (src/mlb_metrics/intraday.py has the replay).

Three steps, each its own flag:

  --make-sample  From the 12-year daily history (scripts/fetch_stock_history.py),
                 the list each day from 2019 on as it would have been
                 published (each year's model fitted on earlier years
                 only), plus 25 other stocks a day picked at random as a
                 control. Writes data/backtest/intraday_sample.csv.
  --fetch        Five-minute bars for every day and stock in the sample from
                 Alpaca (keys in ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY).
                 Writes data/raw/stocks/bars5/<year>.parquet.
  --analyze      Replays each strategy and writes data/backtest/intraday_strategies.json.

The "Intraday strategy test" job runs --fetch and --analyze on a research
branch; the bars are tens of megabytes and are never kept on main.

Usage:
  python scripts/backtest_intraday.py --make-sample [--raw-dir data/raw/stocks]
  python scripts/backtest_intraday.py --fetch [--years 2024-2026] [--feed sip]
  python scripts/backtest_intraday.py --analyze
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlb_metrics import config, intraday  # noqa: E402

SAMPLE_PATH = "data/backtest/intraday_sample.csv"
BARS_DIR = os.path.join(config.STOCK_RAW_DATA_DIR, "bars5")
OUT_PATH = "data/backtest/intraday_strategies.json"
CONTROL_PER_DAY = 25
# A gap down worth buying: the open this far below the last close, in
# units of the stock's usual daily range.
GAP_DOWN = 0.5


def make_sample(raw_dir, first_year):
    import train_daytrading_model as train

    from mlb_metrics import daytrading, stock_data

    prices = stock_data.load(os.path.join(raw_dir, "history.parquet"))
    reports = pd.read_csv(os.path.join(raw_dir, "earnings_history.csv"))
    scored = train.walk_forward(daytrading.features(prices, reports), first_year)
    scored = scored.dropna(subset=["rank", "next_open"])
    listed = scored[scored["rank"] <= config.DAYTRADING_LIST_SIZE].assign(group="list")
    others = scored[scored["rank"] > 100]
    control = others.groupby("for_date").sample(n=CONTROL_PER_DAY, random_state=7)
    sample = pd.concat([listed, control.assign(group="control")])
    mean_range = listed.groupby("for_date")["expected_range"].mean()
    sample["size"] = sample["for_date"].map(mean_range) / sample["expected_range"]
    sample["gap"] = sample["next_open"] / sample["close"] - 1.0
    sample["usual"] = np.exp(sample["llr22"])
    out = sample[["for_date", "symbol", "group", "rank", "confidence", "expected_range", "size", "gap", "usual", "e0"]].copy()
    out["for_date"] = pd.to_datetime(out["for_date"]).dt.strftime("%Y-%m-%d")
    return out.sort_values(["for_date", "group", "rank"]).reset_index(drop=True)


def _year_span(text):
    if not text:
        return None
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def fetch(sample, years, feed, bars_dir=BARS_DIR):
    os.makedirs(bars_dir, exist_ok=True)
    sample = sample.assign(year=sample["for_date"].str[:4].astype(int))
    for year, rows in sample.groupby("year"):
        if years is not None and year not in years:
            continue
        days = [(day, sorted(group["symbol"])) for day, group in rows.groupby("for_date")]
        print(f"{year}: {len(days)} days, {len(rows):,} stock-days")
        bars = intraday.fetch_days(days, feed=feed)
        got = bars.groupby(["date", "symbol"]).ngroups if len(bars) else 0
        print(f"  {len(bars):,} bars for {got:,} of {len(rows):,} stock-days")
        if got < 0.8 * len(rows):
            raise SystemExit(f"Bars for only {got:,} of {len(rows):,} stock-days in {year} - not saving.")
        out = bars.copy()
        for column in ["open", "high", "low", "close", "volume"]:
            out[column] = out[column].astype("float32")
        out["slot"] = out["slot"].astype("int8")
        out[["symbol", "date", "feed"]] = out[["symbol", "date", "feed"]].astype("category")
        out.to_parquet(os.path.join(bars_dir, f"{year}.parquet"), index=False, compression="zstd")


STRATEGIES = {
    "hold": "Buy at the open, sell at the close",
    "orb5": "Opening range breakout, first 5 minutes, stop at the range's low",
    "orb15": "Opening range breakout, first 15 minutes, stop at the range's low",
    "orb30": "Opening range breakout, first 30 minutes, stop at the range's low",
    "orb15_mid": "Opening range breakout, first 15 minutes, stop at the range's middle",
    "orb15_by11": "Opening range breakout, first 15 minutes, only entries by 11:00",
    "orb15_2r": "Opening range breakout, first 15 minutes, target twice the risk",
    "last30_if_up": "Up from the last close by 10:00: buy at 3:30, sell at the close",
    "last30_if_down": "Down from the last close by 10:00: buy at 3:30, sell at the close",
    "gap_down_open": f"Buy a stock that opens more than {GAP_DOWN} of its usual range below the last close, at the open; sell at the close",
    "gap_down_10am": "The same, buying at 10:00 instead",
}


def replay(sample, bars):
    """One row per (strategy, stock-day traded): its gross return."""
    info = sample.set_index(["for_date", "symbol"])
    rows = []
    for (day, symbol), one in bars.groupby(["date", "symbol"], observed=True):
        if (day, symbol) not in info.index:
            continue
        meta = info.loc[(day, symbol)]
        one = one.sort_values("slot")
        if len(one) < 12 or int(one["slot"].iloc[0]) != 0:
            continue                                                          # a thin or late-starting session
        base = {"for_date": day, "symbol": symbol, "group": meta["group"], "size": float(meta["size"]), "e0": float(meta["e0"])}
        entry, exit = intraday.hold(one)
        rows.append({**base, "strategy": "hold", "gross": exit / entry - 1})
        for name, minutes, stop, last, target in [("orb5", 5, "low", None, None), ("orb15", 15, "low", None, None), ("orb30", 30, "low", None, None),
                                                  ("orb15_mid", 15, "mid", None, None), ("orb15_by11", 15, "low", 17, None), ("orb15_2r", 15, "low", None, 2)]:
            trade = intraday.opening_range_breakout(one, minutes, stop=stop, last_entry_slot=last, target_r=target)
            if trade:
                rows.append({**base, "strategy": name, "gross": trade[1] / trade[0] - 1})
        # The last half hour, by how the day began (up or down from the last close by 10:00).
        slots = one.set_index("slot")
        if 6 in slots.index and 72 in slots.index:
            since_close = (1 + meta["gap"]) * float(slots.loc[6, "open"]) / entry - 1
            late = exit / float(slots.loc[72, "open"]) - 1
            rows.append({**base, "strategy": "last30_if_up" if since_close > 0 else "last30_if_down", "gross": late})
        if meta["gap"] < -GAP_DOWN * meta["usual"]:
            rows.append({**base, "strategy": "gap_down_open", "gross": exit / entry - 1})
            ten = one[one["slot"] == 6]
            if len(ten):
                rows.append({**base, "strategy": "gap_down_10am", "gross": exit / float(ten["open"].iloc[0]) - 1})
    return pd.DataFrame(rows)


def _replay_file(args):
    sample, path = args
    bars = pd.read_parquet(path)
    bars["date"] = bars["date"].astype(str)
    bars["symbol"] = bars["symbol"].astype(str)
    feeds = {str(k): int(v) for k, v in bars.groupby("feed", observed=True)["date"].nunique().items()}
    return replay(sample, bars), feeds


def analyze(sample, bars_dir=BARS_DIR):
    from multiprocessing import Pool

    files = sorted(f for f in os.listdir(bars_dir) if f.endswith(".parquet"))
    if not files:
        raise SystemExit(f"No bars in {bars_dir} - run --fetch first.")
    with Pool(min(4, len(files))) as pool:
        results = pool.map(_replay_file, [(sample, os.path.join(bars_dir, name)) for name in files])
    trades = pd.concat([r[0] for r in results], ignore_index=True)
    feeds = {}
    for _, counts in results:
        for feed, count in counts.items():
            feeds[feed] = feeds.get(feed, 0) + count
    report = {"years": [f[:4] for f in files], "days_by_feed": feeds, "gap_down": GAP_DOWN, "strategies": {}}
    print(f"\nDays by feed: {feeds}. Long only; returns in hundredths of a percent a trade; net of 3 each way;")
    print("t judges the same money in every trade, by day; best 10 = the share of the total made on the ten best days.")
    print(f"{'strategy':<15}{'group':<9}{'trades':>8}{'won':>7}{'gross':>8}{'net 3':>8}{'median':>8}{'t':>7}{'losing yrs':>11}{'best 10':>9}")
    for name, label in STRATEGIES.items():
        report["strategies"][name] = {"label": label}
        for group in ["list", "control"]:
            sub = trades[(trades["strategy"] == name) & (trades["group"] == group)]
            result = intraday.summarize(sub)
            report["strategies"][name][group] = result
            if result["trades"]:
                c3 = result["cost_3"]
                best = "-" if c3["best10_share"] is None else f"{c3['best10_share']:.2f}"
                print(f"{name:<15}{group:<9}{result['trades']:>8,}{result['won']:>6.1f}%{result['cost_0']['per_trade_bps']:>8.1f}"
                      f"{c3['per_trade_bps']:>8.1f}{c3['median_bps']:>8.1f}{c3['t']:>7.2f}{c3['losing_years']:>8} of {len(c3['years'])}{best:>9}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make-sample", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--raw-dir", default=config.STOCK_RAW_DATA_DIR)
    parser.add_argument("--first-year", type=int, default=2019)
    parser.add_argument("--years", default=None, help="e.g. 2024-2026; all years in the sample if left out")
    parser.add_argument("--feed", default="sip", choices=["sip", "iex"])
    parser.add_argument("--bars-dir", default=BARS_DIR)
    parser.add_argument("--sample", default=SAMPLE_PATH)
    args = parser.parse_args()
    if args.make_sample:
        sample = make_sample(args.raw_dir, args.first_year)
        os.makedirs(os.path.dirname(SAMPLE_PATH), exist_ok=True)
        sample.to_csv(SAMPLE_PATH, index=False, float_format="%.6g")
        print(f"Wrote {SAMPLE_PATH}: {len(sample):,} stock-days over {sample['for_date'].nunique():,} days "
              f"({(sample['group'] == 'list').sum():,} listed, {(sample['group'] == 'control').sum():,} control).")
    if args.fetch or args.analyze:
        sample = pd.read_csv(args.sample, dtype={"for_date": str, "symbol": str, "group": str})
    if args.fetch:
        fetch(sample, _year_span(args.years), args.feed, args.bars_dir)
    if args.analyze:
        report = analyze(sample, args.bars_dir)
        with open(OUT_PATH, "w") as f:
            json.dump(report, f, indent=1)
        print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
