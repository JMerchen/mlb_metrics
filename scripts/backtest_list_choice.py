"""Which way of choosing the day's 50 serves a trading program best?

The current list ranks stocks by the chance of a 3% day, which favors
stocks that are always jumpy. The alternatives rank by unusual activity:
the expected range over the stock's own usual (last year, as the feed's
range_vs_usual; or last month), with or without requiring an expected
move of 3% or more. Each list is judged the way scripts/backtest_bot_value.py
judges the page: four common intraday setups, net of costs, compared
with the current list within the same day - over the whole list, and
head to head between the stocks only on one list and only on the other.

Result (December 2026; 2019-2026; net of costs, hundredths of a percent
a trade; same-day comparisons, t by day):
- The current list is mostly stocks that are always jumpy (its median
  stock is expected to move 0.96 times its own usual). Ranking by
  unusual activity swaps a third to two thirds of it. Ranked purely by
  it, the list moves less (3.71% against 4.91%); requiring an expected
  move of 3% keeps the size (4.63-4.79%) but leaves about 42 stocks a day.
- Breakouts do better on the unusual lists: the stocks only on "unusual
  against last month, 3%+" beat the stocks only on the current list by
  15.1 (t 4.35; ahead in 7 of 8 years), against last year by 10.5 (t 3.23;
  6 of 8). Pullbacks go the other way (-7.4, t -1.84; behind in 7 of 8).
  The move back above the day's average and the strong open: no clear
  difference.
- So the best list depends on the program's setups. Per trade, every
  setup on every list is still near break-even or a loss after costs.

Usage:
  python scripts/backtest_list_choice.py --scored scored.pkl --pair SAMPLE.csv:BARS_DIR [--pair ...]
     (--scored: train_daytrading_model.walk_forward's table; each --pair is
      a sample and the five-minute bars fetched for it)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import backtest_bot_value as bot  # noqa: E402
from mlb_metrics import config  # noqa: E402

SIZE = config.DAYTRADING_LIST_SIZE
LISTS = ["current", "unusual_year", "unusual_year_3pct", "unusual_month_3pct"]


def lists(scored):
    """Each list's membership, one row per liquid stock-day on any list."""
    sc = scored[scored["dollar_volume_22"] >= config.DAYTRADING_MIN_DOLLAR_VOLUME].copy()
    sc["for_date"] = pd.to_datetime(sc["for_date"]).dt.strftime("%Y-%m-%d")
    sc["vs_year"] = sc["expected_range"] / sc["usual_range"]
    sc["vs_month"] = sc["expected_range"] / (np.exp(np.exp(sc["llr22"])) - 1)

    def top(column, where=None):
        values = sc[column] if where is None else sc[column].where(where)
        return values.groupby(sc["for_date"]).rank(ascending=False, method="first") <= SIZE

    big = sc["expected_range"] >= config.DAYTRADING_BIG_RANGE
    out = sc[["for_date", "symbol", "e0", "next_range", "vs_year"]].copy()
    out["current"] = sc["rank"] <= SIZE
    out["unusual_year"] = top("vs_year")
    out["unusual_year_3pct"] = top("vs_year", big)
    out["unusual_month_3pct"] = top("vs_month", big)
    return out[out[LISTS].any(axis=1)].rename(columns={"for_date": "date"})


def trades(pairs):
    """Every setup's result on every stock-day with bars (stops and
    targets scaled by the stock's own last month, as a program could)."""
    gs, metas = [], []
    for sample_path, bars_dir in pairs:
        sample = pd.read_csv(sample_path, dtype={"for_date": str, "symbol": str, "group": str})
        g, meta = bot.wide(bars_dir, sample)
        gs.append(g)
        metas.append(meta)
    g = {c: np.vstack([x[c] for x in gs]) for c in gs[0]}
    meta = pd.concat(metas, ignore_index=True)
    first = (~meta.duplicated(["for_date", "symbol"])).to_numpy()
    g = {c: v[first] for c, v in g.items()}
    meta = meta[first].reset_index(drop=True)
    own = np.exp(meta["usual"].to_numpy(float)) - 1
    g["usual"] = own
    sig = bot.signals(g)
    rows = [pd.DataFrame({"setup": s, "date": meta["for_date"], "symbol": meta["symbol"], "net": bot.trade(g, sig[s], own) - bot.COST}).dropna(subset=["net"])
            for s in bot.SETUPS]
    return pd.concat(rows, ignore_index=True), meta[["for_date", "symbol"]].rename(columns={"for_date": "date"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", required=True)
    parser.add_argument("--pair", action="append", required=True)
    parser.add_argument("--out", default="data/backtest/list_choice.json")
    args = parser.parse_args()
    member = lists(pd.read_pickle(args.scored))
    t, with_bars = trades([p.split(":", 1) for p in args.pair])
    t = t.merge(member, on=["date", "symbol"], how="inner")
    covered = member.merge(with_bars, on=["date", "symbol"], how="inner")
    names = LISTS[1:]
    report = {"lists": {}}
    for name in LISTS:
        rows = member[member[name]]
        report["lists"][name] = {"stocks_a_day": round(float(rows.groupby("date").size().mean()), 1),
                                 "share_with_bars": round(float(covered[name].sum() / max(1, rows.shape[0])) * 100, 1),
                                 "moved_pct": round(float(rows["next_range"].mean()) * 100, 2),
                                 "big_day_pct": round(float((rows["next_range"] >= config.DAYTRADING_BIG_RANGE).mean()) * 100, 1),
                                 "earnings_pct": round(float(rows["e0"].mean()) * 100, 1),
                                 "median_vs_usual": round(float(rows["vs_year"].median()), 2), "setups": {}}
    print("Net of costs, hundredths of a percent a trade; each list against the current one on the same day, t by day.\n")
    for setup in bot.SETUPS:
        s = t[t["setup"] == setup]
        cur = s[s["current"]].set_index("date")["net"]
        report["lists"]["current"]["setups"][setup] = {"net_bps": round(float(cur.mean()) * 1e4, 1), "trades": int(len(cur))}
        print(f"{setup}: current list {cur.mean() * 1e4:+.1f} a trade ({len(cur):,} trades)")
        for name in names:
            new = s[s[name]].set_index("date")["net"]
            only_new = s[s[name] & ~s["current"]].set_index("date")["net"]
            only_cur = s[s["current"] & ~s[name]].set_index("date")["net"]
            whole, head = bot.paired(new, cur), bot.paired(only_new, only_cur)
            report["lists"][name]["setups"][setup] = {"net_bps": round(float(new.mean()) * 1e4, 1), "trades": int(len(new)),
                                                      "vs_current": whole, "only_new_vs_only_current": head}
            print(f"   {name:<20} {new.mean() * 1e4:+6.1f} a trade; against current {whole['diff_bps']:+5.1f} (t {whole['t']:+.2f}); "
                  f"stocks only on it against stocks only on current {head['diff_bps']:+5.1f} (t {head['t']:+.2f})")
    print()
    for name, r in report["lists"].items():
        print(f"{name:<20} {r['stocks_a_day']} stocks a day ({r['share_with_bars']}% with bars), moved {r['moved_pct']}%, "
              f"3% days {r['big_day_pct']}%, earnings {r['earnings_pct']}%, median expected/usual {r['median_vs_usual']}")
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
