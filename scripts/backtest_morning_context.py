"""Does what is known by 9:15 pick a better watch list than the night
before? (scripts/research_morning_context.py fetches the overnight
trading and news; this tests them.)

For every S&P 500 stock and day, from the overnight data:
  - the overnight move: the last price by 9:15 against the last close
    (after-hours and premarket), in units of the stock's usual day;
  - the overnight range, in the same units;
  - overnight trading volume against the stock's own last 20 mornings;
  - overnight news stories about it - counted only when the headline
    names the company, since stories are sometimes tagged with the wrong
    one (ticker collisions with foreign listings);
and for the market: the typical stock's overnight move, SPY's, and how
many stories came out.

The night-before forecast (src/mlb_metrics/daytrading.py) is the bar to
beat. Each year is forecast by models fitted only on the years before;
the measure is the day's high-low range in the regular session, and the
list's quality is what the day's 50 picks then did.

Result (December 2026; 968,678 stock-days 2019-2026; Alpaca's news only
reaches back to 2026, so news played no part in the walk-forward):
- The refresh barely changes the list: R-squared on the log range 0.528
  to 0.543 with the stock's and the market's overnight trading; the daily
  50 moved 5.15% against 5.12% and held 27.6 of the day's true top 50
  against 27.4. Overnight volume against the stock's usual added nothing.
- The overnight move says little about which way the session goes: a
  stock down a full usual day or more overnight went on to lose 19
  hundredths in the session (48% closed up); everything else was within
  a few hundredths of even.

Usage:
  python scripts/backtest_morning_context.py --scored scored.pkl [--morning-dir data/raw/stocks/morning]
     (--scored: train_daytrading_model.walk_forward's table, every stock-day 2019 on)
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config  # noqa: E402

PART_ORDER = {"close": 0, "after": 1, "pre": 2}
NAME_NOISE = {"inc", "inc.", "corp", "corp.", "corporation", "company", "co", "co.", "the", "group", "holdings", "plc", "ltd", "&", "class", "a", "b", "c", "(class", "a)", "b)", "c)"}
MORNING = ["om_move", "om_range", "om_volume", "om_news", "mkt_move", "mkt_spy", "mkt_news"]


def overnight(morning_dir):
    """One row per stock and day: the last close, the last price by 9:15,
    the overnight high, low and dollar volume."""
    frames = []
    for path in sorted(glob.glob(os.path.join(morning_dir, "*_bars.parquet"))):
        b = pd.read_parquet(path)
        b["order"] = b["part"].map(PART_ORDER)
        b = b.sort_values(["date", "symbol", "order", "hour"])
        close = b[b["part"] == "close"].groupby(["date", "symbol"])["close"].last().rename("prev_close")
        night = b[b["part"] != "close"]
        agg = night.assign(dollars=night["volume"] * night["close"]).groupby(["date", "symbol"]).agg(
            last=("close", "last"), high=("high", "max"), low=("low", "min"), dollars=("dollars", "sum"))
        frames.append(pd.concat([close, agg], axis=1).reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["last"] = out["last"].fillna(out["prev_close"])
    out["dollars"] = out["dollars"].fillna(0.0)
    return out


def name_words(name):
    words = [w for w in re.split(r"[\s,]+", str(name).lower()) if w and w not in NAME_NOISE]
    return words[:1]


def news_counts(morning_dir, universe):
    """Stories a stock got overnight whose headline names it."""
    words = {row.symbol: [re.compile(rf"\b{re.escape(w)}\b") for w in name_words(row.name)] for row in universe.itertuples()}
    rows = []
    for path in sorted(glob.glob(os.path.join(morning_dir, "*_news.parquet"))):
        n = pd.read_parquet(path)
        n = n.assign(symbol=n["symbols"].str.split(",")).explode("symbol")
        n = n[n["symbol"].isin(words.keys())]
        lower = n["headline"].str.lower()
        named = [any(w.search(h) for w in words[s]) or f"({s.lower()})" in h for s, h in zip(n["symbol"], lower)]
        rows.append(n[named].groupby(["date", "symbol"]).size().rename("stories"))
    return pd.concat(rows).reset_index()


def features(scored, night, stories):
    usual = np.exp(scored["llr22"])                                        # the stock's usual day (log range, last month)
    s = scored[["date", "for_date", "symbol", "central", "next_lr", "next_range", "next_open", "next_close", "llr22", "e0", "dollar_volume_22"]].copy()
    s["key_date"] = pd.to_datetime(s["for_date"]).dt.strftime("%Y-%m-%d")
    night = night.copy()
    night["move"] = night["last"] / night["prev_close"] - 1
    night["range"] = night["high"] / night["low"] - 1
    night = night.sort_values(["symbol", "date"])
    typical = night.groupby("symbol")["dollars"].transform(lambda x: x.shift(1).rolling(20, min_periods=10).median())
    night["volume_rel"] = np.log((night["dollars"] + 1e4) / (typical + 1e4))
    s = s.merge(night[["date", "symbol", "move", "range", "volume_rel"]].rename(columns={"date": "key_date"}), on=["key_date", "symbol"], how="left")
    s = s.merge(stories.rename(columns={"date": "key_date"}), on=["key_date", "symbol"], how="left")
    s["stories"] = s["stories"].fillna(0)
    u = usual.to_numpy()
    s["om_move"] = np.log1p(np.abs(s["move"]) / u)
    s["om_range"] = np.log1p(s["range"].fillna(0) / u)
    s["om_volume"] = s["volume_rel"].fillna(0.0)                           # too little history yet: taken as usual
    s["om_news"] = np.log1p(s["stories"])
    market = night[~night["symbol"].isin(["SPY", "QQQ", "IWM"])].groupby("date")["move"].apply(lambda x: x.abs().median()).rename("mkt_move")
    spy = night[night["symbol"] == "SPY"].set_index("date")["move"].abs().rename("mkt_spy")
    news = stories.groupby("date")["stories"].sum().rename("mkt_news")
    s = s.join(np.log(market + 1e-4), on="key_date").join(np.log(spy + 1e-4), on="key_date").join(np.log1p(news), on="key_date")
    return s.dropna(subset=["next_lr", "central", "move"] + ["mkt_move", "mkt_spy"]).assign(mkt_news=lambda x: x["mkt_news"].fillna(0))


def fit_predict(train, test, columns):
    a = np.column_stack([np.ones(len(train))] + [train[c].to_numpy(float) for c in columns])
    y = np.log(train["next_lr"].to_numpy(float))
    w = np.linalg.lstsq(a, y, rcond=None)[0]
    b = np.column_stack([np.ones(len(test))] + [test[c].to_numpy(float) for c in columns])
    return b @ w, y - a @ w, dict(zip(["intercept"] + columns, np.round(w, 3)))


def walk_forward(s, columns, first_year):
    preds, chances = [], []
    s = s.assign(year=pd.to_datetime(s["key_date"]).dt.year)
    weights = None
    for year in sorted(y for y in s["year"].unique() if y >= first_year):
        train, test = s[s["year"] < year], s[s["year"] == year]
        p, residual, weights = fit_predict(train, test, columns)
        need = np.log(np.log(1 + config.DAYTRADING_BIG_RANGE)) - p
        chance = 1 - np.searchsorted(np.sort(residual), need) / len(residual)
        preds.append(pd.Series(p, index=test.index))
        chances.append(pd.Series(chance, index=test.index))
    return pd.concat(preds), pd.concat(chances), weights


def judge(s, pred, chance, size):
    t = s.loc[pred.index].assign(pred=pred, chance=chance)
    y = np.log(t["next_lr"])
    liquid = t["dollar_volume_22"] >= config.DAYTRADING_MIN_DOLLAR_VOLUME
    t = t[liquid]
    rank = t.groupby("key_date")["chance"].rank(ascending=False, method="first")
    best = t.groupby("key_date")["next_range"].rank(ascending=False, method="first")
    top = t[rank <= size]
    return {"r2": round(float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4), "mae": round(float((y - pred).abs().mean()), 4),
            "list_range_pct": round(float(top["next_range"].mean()) * 100, 2), "list_big_pct": round(float((top["next_range"] >= config.DAYTRADING_BIG_RANGE).mean()) * 100, 1),
            "list_said_pct": round(float(top["chance"].mean()) * 100, 1), "overlap_with_best": round(float(((rank <= size) & (best <= size)).groupby(t["key_date"]).sum().mean()), 1),
            "best_possible_range_pct": round(float(t.loc[best <= size, "next_range"].mean()) * 100, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", required=True)
    parser.add_argument("--morning-dir", default=os.path.join(config.STOCK_RAW_DATA_DIR, "morning"))
    parser.add_argument("--universe", default=os.path.join(config.STOCK_RAW_DATA_DIR, "universe.csv"))
    parser.add_argument("--first-test-year", type=int, default=2020)
    parser.add_argument("--out", default="data/backtest/morning_context.json")
    args = parser.parse_args()
    universe = pd.read_csv(args.universe)
    s = features(pd.read_pickle(args.scored), overnight(args.morning_dir), news_counts(args.morning_dir, universe))
    print(f"{len(s):,} stock-days with overnight data, {s['key_date'].min()} to {s['key_date'].max()}; "
          f"{(s['stories'] > 0).mean():.1%} had named news overnight.")
    report = {"stock_days": int(len(s))}
    sets = {"night before": ["central"], "night before + the stock's morning": ["central", "om_move", "om_range", "om_volume", "om_news"],
            "night before + the stock's morning + the market's": ["central"] + MORNING}
    size = config.DAYTRADING_LIST_SIZE
    for label, columns in sets.items():
        pred, chance, weights = walk_forward(s, columns, args.first_test_year)
        result = judge(s, pred, chance, size)
        report[label] = {**result, "weights_last_year": {k: float(v) for k, v in weights.items()}}
        print(f"\n{label}: R-squared {result['r2']}, miss {result['mae']}")
        print(f"  daily {size}: moved {result['list_range_pct']}% (best possible {result['best_possible_range_pct']}%), "
              f"{result['list_big_pct']}% made a {config.DAYTRADING_BIG_RANGE:.0%} day against {result['list_said_pct']}% said; "
              f"{result['overlap_with_best']} of the day's true top {size} on it")
        print(f"  weights (last year's fit): {weights}")
    # Context for a trading program: does the overnight move say which way the session goes?
    t = s[s["key_date"] >= f"{args.first_test_year}-01-01"].copy()
    t["session"] = t["next_close"] / t["next_open"] - 1
    t["night"] = pd.cut(t["move"] / np.exp(t["llr22"]), [-np.inf, -1, -0.5, -0.2, 0.2, 0.5, 1, np.inf])
    side = t.groupby("night", observed=True).agg(n=("session", "size"), session_bps=("session", lambda x: x.mean() * 1e4),
                                                 up_share=("session", lambda x: (x > 0).mean() * 100), range_pct=("next_range", lambda x: x.mean() * 100))
    print("\nThe session (open to close) by the overnight move, in units of the stock's usual day:")
    print(side.round(1).to_string())
    report["session_by_overnight_move"] = {str(k): {c: round(float(v), 2) for c, v in row.items()} for k, row in side.iterrows()}
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
