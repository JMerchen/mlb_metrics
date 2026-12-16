"""How much does what the day-trading page gives a trading program
improve the program's own decisions?

The program's rules are its own, so this stands in four common intraday
setups (long only; each acts on a bar's close and buys at the next bar's
open, so it only ever uses what has already happened):

  breakout   - the first bar after 9:45 to close above the first 15 minutes' high
  vwap       - after 10:00, the first close back above the day's volume-weighted
               average price after three closes below it
  drive      - up more than half a day's usual move by 10:00: buy at 10:00
  pullback   - up on the day and above the average price at 10:30, then a bar
               that dips to it

Each has a stop half a "scale" below the entry and a target one scale
above, else it sells at the close. A setup's result is measured net of 3
hundredths of a percent each way.

Then, for what the page provides, how much it changes the setups'
results - always comparing within the same day, so a strong or weak
market cannot pass for an effect:

  the list     setups on the list's stocks against setups on random ones,
               and against the plain list a program could build itself at
               wakeup (last month's 50 widest movers): the stocks only on
               ours against the stocks only on theirs
  the rank     ranks 1-10 against 41-50
  the flags    earnings day; expected range well above the stock's usual
  the forecast the scale set by our expected range against the scale the
               program could compute itself (the stock's last month)
  the morning  (with --morning-dir, from scripts/research_morning_context.py)
               a big overnight move (half a usual day or more), heavy
               overnight trading (twice its usual or more), news naming the
               stock overnight, and which way it moved overnight

Result (December 2026; 2019-2026, 169,638 stock-days; net of costs, in
hundredths of a percent a trade; same-day differences, t by day; 40
comparisons, so a t near 2 can be luck, near 3-4 rarely is):
- Context that helps: for breakouts, a stock expected to move well above
  its usual (range_vs_usual 1.3 or more) did +16.3 better than the rest
  of the list (t 4.0; ahead in 7 of 8 years, behind in 2020; +19.7, t
  2.8, without earnings days), and earnings days +13.6 (t 3.1). Per
  trade that is the difference between losing about 4 and breaking even:
  it tells a program which breakouts to take, not that breakouts pay.
- Which stocks: pullbacks did better on the list's stocks than on random
  ones (+6.1, t 3.1); breakouts did worse (-6.2, t -3.6). Against the
  plain list a program could build at wakeup (last month's 50 widest
  movers), the stocks only on ours did no better (breakouts +4.3, t 1.9;
  the rest about 0). Rank 1-10 against 41-50: no difference.
- The forecast as a scale for stops and targets: no better than the
  stock's own last month (every setup within 0.3).
- Overnight (2019-2026; news 2026 only): a big overnight move or heavy
  overnight trading changed nothing; news overnight +14.3 for breakouts
  (t 1.8, one year); up overnight against down +5.1 for breakouts (t 2.1).

Usage:
  python scripts/backtest_bot_value.py --sample S.csv --bars-dir D [--naive-sample N.csv --naive-bars-dir ND]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

COST = 6e-4
NONE = 999
SETUPS = ["breakout", "vwap", "drive", "pullback"]


def wide(bars_dir, sample):
    keys, grids = [], {c: [] for c in ["open", "high", "low", "close", "volume"]}
    for path in sorted(glob.glob(os.path.join(bars_dir, "*.parquet"))):
        bars = pd.read_parquet(path)
        bars = bars[bars["slot"] < 78]
        key = bars["date"].astype(str) + "|" + bars["symbol"].astype(str)
        codes, unique = pd.factorize(key)
        g = {c: np.full((len(unique), 78), np.nan) for c in grids}
        for c in grids:
            g[c][codes, bars["slot"].to_numpy()] = bars[c].to_numpy()
        keep = ~np.isnan(g["open"][:, 0]) & (np.sum(~np.isnan(g["open"]), axis=1) >= 60)
        keys.append(np.asarray(unique)[keep])
        for c in grids:
            grids[c].append(g[c][keep])
    keys = np.concatenate(keys)
    out = {c: np.vstack(v) for c, v in grids.items()}
    meta = sample.assign(key=sample["for_date"] + "|" + sample["symbol"]).drop_duplicates("key").set_index("key")
    present = np.isin(keys, meta.index)
    out = {c: v[present] for c, v in out.items()}
    return out, meta.loc[keys[present]].reset_index()


def first_true(mask, start=None):
    if start is not None:
        mask = mask & (np.arange(mask.shape[1])[None, :] >= start[:, None])
    return np.where(mask.any(axis=1), mask.argmax(axis=1), NONE)


def signals(g):
    """Each setup's signal bar (the bar on whose close it acts), or NONE."""
    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
    filled = pd.DataFrame(c).ffill(axis=1).to_numpy()
    typical = (h + l + c) / 3
    dollars = np.nan_to_num(typical * v)
    vwap = np.cumsum(dollars, axis=1) / np.maximum(np.cumsum(np.nan_to_num(v), axis=1), 1)
    slots = np.arange(78)[None, :]
    usual = g["usual"][:, None]
    first_high = np.nanmax(h[:, :3], axis=1)[:, None]
    out = {"breakout": first_true((c > first_high) & (slots >= 3))}
    below = (filled < vwap).astype(int)
    three_below = np.zeros_like(below)
    three_below[:, 3:] = below[:, :-3] & below[:, 1:-2] & below[:, 2:-1]
    out["vwap"] = first_true((filled > vwap) & (three_below == 1) & (slots >= 6))
    up_by_ten = filled[:, 5] / o[:, 0] - 1
    out["drive"] = np.where(up_by_ten > 0.5 * usual[:, 0], 5, NONE)
    ok = (filled[:, 11] > o[:, 0]) & (filled[:, 11] > vwap[:, 11])
    touch = (l <= vwap) & (slots >= 12)
    out["pullback"] = np.where(ok, first_true(touch), NONE)
    return out


def trade(g, signal, scale):
    """Buy the bar after the signal at its open; stop half a scale below,
    target one scale above, else the close. Returns gross return (nan
    where there was no trade)."""
    o, h, l = g["open"], g["high"], g["low"]
    last = pd.DataFrame(g["close"]).ffill(axis=1).to_numpy()[:, -1]
    rows = np.arange(len(o))
    entry_slot = np.where(signal < 77, signal + 1, NONE)
    traded = entry_slot < NONE
    entry_slot_c = np.minimum(entry_slot, 77)
    entry = o[rows, entry_slot_c]
    traded &= ~np.isnan(entry)
    stop = entry * (1 - 0.5 * scale)
    target = entry * (1 + scale)
    after = np.arange(78)[None, :] >= entry_slot_c[:, None]
    hit_stop = first_true(np.where(np.isnan(l), False, l <= stop[:, None]) & after)
    hit_target = first_true(np.where(np.isnan(h), False, h >= target[:, None]) & after)
    stopped = (hit_stop < NONE) & (hit_stop <= hit_target)                  # same bar: the stop (worse for us)
    exit_price = np.where(stopped, np.minimum(stop, np.where(hit_stop == entry_slot_c, stop, o[rows, np.minimum(hit_stop, 77)])),
                          np.where(hit_target < NONE, np.maximum(target, o[rows, np.minimum(hit_target, 77)]), last))
    out = exit_price / entry - 1
    return np.where(traded, out, np.nan)


def paired(a, b):
    """Same-day difference of two groups' average results: mean, t by day."""
    d = (a.groupby("date").mean() - b.groupby("date").mean()).dropna()
    return {"diff_bps": round(float(d.mean()) * 1e4, 1), "t": round(float(d.mean() / d.std() * np.sqrt(len(d))), 2) if len(d) > 2 else None, "days": int(len(d))}


def run(sample_path, bars_dir, naive_sample=None, naive_bars=None):
    sample = pd.read_csv(sample_path, dtype={"for_date": str, "symbol": str, "group": str})
    g, meta = wide(bars_dir, sample)
    if naive_sample and naive_bars and os.path.isdir(naive_bars):
        ns = pd.read_csv(naive_sample, dtype={"for_date": str, "symbol": str, "group": str})
        g2, m2 = wide(naive_bars, ns)
        g = {c: np.vstack([g[c], g2[c]]) for c in g}
        meta = pd.concat([meta, m2], ignore_index=True)
    # The sample's "usual" is the stock's average log high-low range over the
    # last month: the scale a program could compute itself at wakeup.
    own = np.exp(meta["usual"].to_numpy(float)) - 1
    g["usual"] = own
    ours = meta["expected_range"].to_numpy(float)
    sig = signals(g)
    rows = []
    for setup in SETUPS:
        for scale_name, scale in [("ours", ours), ("own", own)]:
            r = trade(g, sig[setup], scale) - COST
            rows.append(pd.DataFrame({"setup": setup, "scale": scale_name, "date": meta["for_date"], "symbol": meta["symbol"], "group": meta["group"],
                                      "rank": meta["rank"], "e0": meta["e0"], "ratio": meta["expected_range"] / (np.exp(meta["usual"]) - 1), "net": r}).dropna(subset=["net"]))
    return pd.concat(rows, ignore_index=True), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--bars-dir", required=True)
    parser.add_argument("--naive-sample")
    parser.add_argument("--naive-bars-dir")
    parser.add_argument("--naive-list", help="csv of for_date,symbol on the plain list (last month's 50 widest)")
    parser.add_argument("--morning-dir", help="overnight trading and news (scripts/research_morning_context.py)")
    parser.add_argument("--universe", default="data/raw/stocks/universe.csv")
    parser.add_argument("--out", default="data/backtest/bot_value.json")
    args = parser.parse_args()
    t, meta = run(args.sample, args.bars_dir, args.naive_sample, args.naive_bars_dir)
    if args.morning_dir:
        import backtest_morning_context as morning

        night = morning.overnight(args.morning_dir)
        night = night.sort_values(["symbol", "date"])
        typical = night.groupby("symbol")["dollars"].transform(lambda x: x.shift(1).rolling(20, min_periods=10).median())
        night["night_move"] = night["last"] / night["prev_close"] - 1
        night["night_volume"] = (night["dollars"] + 1e4) / (typical + 1e4)
        stories = morning.news_counts(args.morning_dir, pd.read_csv(args.universe))
        night = night.merge(stories, on=["date", "symbol"], how="left").fillna({"stories": 0})
        usual = meta.assign(usual_frac=np.exp(meta["usual"]) - 1)[["for_date", "symbol", "usual_frac"]].drop_duplicates(["for_date", "symbol"])
        t = t.merge(night[["date", "symbol", "night_move", "night_volume", "stories"]], on=["date", "symbol"], how="left")
        t = t.merge(usual.rename(columns={"for_date": "date"}), on=["date", "symbol"], how="left")
        t["night_rel"] = t["night_move"] / t["usual_frac"]
    report = {"setups": {}}
    print(f"{meta.shape[0]:,} stock-days. Net of costs, hundredths of a percent a trade; differences are same-day, t by day.\n")
    for setup in SETUPS:
        base = t[(t["setup"] == setup) & (t["scale"] == "ours")]
        listed, control = base[base["group"] == "list"], base[base["group"] == "control"]
        rep = {"trades_list": int(len(listed)), "net_list_bps": round(float(listed["net"].mean()) * 1e4, 1),
               "net_control_bps": round(float(control["net"].mean()) * 1e4, 1), "list_vs_random": paired(listed.set_index("date")["net"], control.set_index("date")["net"])}
        if (base["group"] == "naive_only").any():
            naive = pd.read_csv(args.naive_list, dtype={"for_date": str}) if args.naive_list else None
            ours_only = listed[~(listed["date"] + "|" + listed["symbol"]).isin(set(naive["for_date"] + "|" + naive["symbol"]))] if naive is not None else listed
            rep["ours_only_vs_theirs_only"] = paired(ours_only.set_index("date")["net"], base[base["group"] == "naive_only"].set_index("date")["net"])
        rep["top10_vs_41_50"] = paired(listed[listed["rank"] <= 10].set_index("date")["net"], listed[listed["rank"] > 40].set_index("date")["net"])
        rep["earnings_vs_not"] = paired(listed[listed["e0"] == 1].set_index("date")["net"], listed[listed["e0"] == 0].set_index("date")["net"])
        rep["above_usual_vs_not"] = paired(listed[listed["ratio"] >= 1.3].set_index("date")["net"], listed[listed["ratio"] < 1.3].set_index("date")["net"])
        if "night_rel" in listed:
            known = listed.dropna(subset=["night_rel"])
            big = known["night_rel"].abs() >= 0.5
            rep["big_overnight_move_vs_not"] = paired(known[big].set_index("date")["net"], known[~big].set_index("date")["net"])
            heavy = known["night_volume"] >= 2
            rep["heavy_overnight_trading_vs_not"] = paired(known[heavy].set_index("date")["net"], known[~heavy].set_index("date")["net"])
            rep["overnight_news_vs_none"] = paired(known[known["stories"] > 0].set_index("date")["net"], known[known["stories"] == 0].set_index("date")["net"])
            rep["up_overnight_vs_down"] = paired(known[known["night_move"] > 0].set_index("date")["net"], known[known["night_move"] < 0].set_index("date")["net"])
        own = t[(t["setup"] == setup) & (t["scale"] == "own") & (t["group"] == "list")].set_index(["date", "symbol"])["net"]
        mine = listed.set_index(["date", "symbol"])["net"]
        both = pd.concat([mine.rename("ours"), own.rename("own")], axis=1).dropna()
        d = (both["ours"] - both["own"]).groupby(level=0).mean()
        rep["our_scale_vs_own"] = {"diff_bps": round(float(d.mean()) * 1e4, 1), "t": round(float(d.mean() / d.std() * np.sqrt(len(d))), 2)}
        report["setups"][setup] = rep
        print(f"{setup}: {rep['trades_list']:,} trades on the list, {rep['net_list_bps']:+.1f} a trade (random stocks {rep['net_control_bps']:+.1f})")
        for k in ["list_vs_random", "ours_only_vs_theirs_only", "top10_vs_41_50", "earnings_vs_not", "above_usual_vs_not", "our_scale_vs_own",
                  "big_overnight_move_vs_not", "heavy_overnight_trading_vs_not", "overnight_news_vs_none", "up_overnight_vs_down"]:
            if k in rep:
                t_text = "n/a" if rep[k]["t"] is None else f"{rep[k]['t']:+.2f}"
                print(f"   {k:<26} {rep[k]['diff_bps']:+7.1f}  (t {t_text})")
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
