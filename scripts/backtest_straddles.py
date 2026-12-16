"""Buy an at-the-money straddle (a call and a put at the same strike) on
the day-trading list's stocks at 9:35 (by 10:00) and sell it the same day: does it
pay, and does it pay more when our range forecast is high next to the
move the option price already allows for? (src/mlb_metrics/straddles.py
has the replay.)

Each day from --start, for the list's ranks 1-10 (the biggest expected
movers), ranks 41-50, and 10 of the random control stocks
(data/backtest/intraday_sample.csv, from scripts/backtest_intraday.py
--make-sample):

  --fetch    from Alpaca: the stocks' five-minute bars, the contracts of
             the nearest expiry (expired ones too), and both legs'
             five-minute bars. Keys in ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY.
             Writes data/raw/stocks/options/<year>_picks.parquet and <year>_bars.parquet.
  --analyze  replays held to the close, and with profit targets, net of
             crossing the spread at 0, 2 and 5% of the price each way
             (there are no historical bid and ask prices, so this is a
             guess, given at several levels). Writes data/backtest/straddles.json.

Result (December 2026; 21,023 straddles picked from February 2024 to
December 2026, 8,401 with trades in both legs early enough and late
enough to replay - option prices here are built from trades, which are
sparse, so the replay leans to the busiest options):
- Held to the close, straddles lost money in every expiry group, band and
  year at 2% each way, and nearly everywhere before costs too. Those
  bought on their expiry day lost 10-18% of what they cost before costs:
  the option price already allows for more movement than the day brings.
- The higher our forecast stood next to the option price, the less they
  lost (3-5 days to expiry: -6.5% in the lowest fifth to -1.2% in the
  highest, at 2% each way). The highest fifth made +2.8% before costs
  (t 2.3) - and +0.8% at 1% each way (t 0.7), -1.2% at 2%. Spreads on
  single-stock options are rarely under 1% each way.
- Profit targets (sell when up 25% or 50%, with or without a 30% stop)
  did no better than holding.
- Our forecast of the day's high-low range, made from the night before,
  explains it about as well as the option price the next morning, and
  better with a few days to expiry (R-squared on the log range: expiry
  day 0.573 against 0.568; 4 days 0.571 against 0.498; both together
  0.618 and 0.597). The option market knows something ours does not, and
  the other way round - but buying the movement costs more than it pays.

Usage:
  python scripts/backtest_straddles.py --fetch [--start 2024-02-01] [--end 2026-12-31]
  python scripts/backtest_straddles.py --analyze
"""

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, intraday, straddles  # noqa: E402

SAMPLE_PATH = "data/backtest/intraday_sample.csv"
OUT_DIR = os.path.join(config.STOCK_RAW_DATA_DIR, "options")
OUT_PATH = "data/backtest/straddles.json"
COSTS = (0.0, 0.02, 0.05)
RULES = {"hold": (None, None), "target25": (0.25, None), "target50": (0.5, None), "target50_stop30": (0.5, 0.3)}


def pick_stocks(sample):
    listed = sample[sample["group"] == "list"]
    top = listed[listed["rank"] <= 10].assign(band="rank 1-10")
    low = listed[listed["rank"] > 40].assign(band="rank 41-50")
    control = sample[sample["group"] == "control"].groupby("for_date").head(10).assign(band="control")
    return pd.concat([top, low, control])


def _clients():
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.trading.client import TradingClient

    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not set - add them as the repository's Actions secrets.")
    return (StockHistoricalDataClient(key, secret), OptionHistoricalDataClient(key, secret), TradingClient(key, secret, paper=True, raw_data=True))


def contracts_for(trading, symbols, day):
    """Every call and put on `symbols` expiring within a month of `day`,
    expired or not (some stocks list only monthly options)."""
    from alpaca.trading.enums import AssetStatus
    from alpaca.trading.requests import GetOptionContractsRequest

    rows = []
    for status in (AssetStatus.INACTIVE, AssetStatus.ACTIVE):
        token = None
        while True:
            request = GetOptionContractsRequest(underlying_symbols=list(symbols), status=status, expiration_date_gte=day,
                                                expiration_date_lte=(pd.Timestamp(day) + pd.Timedelta(days=35)).date(), limit=10000, page_token=token)
            response = trading.get_option_contracts(request)
            for c in response.get("option_contracts") or []:
                rows.append({"underlying": c["underlying_symbol"], "symbol": c["symbol"], "type": c["type"],
                             "strike": float(c["strike_price"]), "expiration": c["expiration_date"]})
            token = response.get("next_page_token")
            if not token:
                break
    return pd.DataFrame(rows).drop_duplicates("symbol") if rows else pd.DataFrame()


def option_bars(client, symbols, day):
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    start = pd.Timestamp(f"{day} 09:30", tz=intraday.NEW_YORK).to_pydatetime()
    end = pd.Timestamp(f"{day} 16:00", tz=intraday.NEW_YORK).to_pydatetime()
    frame = client.get_option_bars(OptionBarsRequest(symbol_or_symbols=list(symbols), timeframe=TimeFrame(5, TimeFrameUnit.Minute), start=start, end=end)).df
    return intraday.session_bars(frame.reset_index() if frame is not None and len(frame) else None, day)


def fetch(sample, start, end):
    stock_client, option_client, trading = _clients()
    chosen = pick_stocks(sample)
    chosen = chosen[(chosen["for_date"] >= start) & (chosen["for_date"] <= end)]
    os.makedirs(OUT_DIR, exist_ok=True)
    for year, rows in chosen.groupby(chosen["for_date"].str[:4]):
        picks, bars, missing = [], [], {"no stock price": 0, "no contracts": 0, "no option trades": 0}
        days = sorted(rows["for_date"].unique())
        print(f"{year}: {len(days)} days, {len(rows):,} stock-days", flush=True)
        for at, day in enumerate(days):
            today = rows[rows["for_date"] == day]
            symbols = sorted(today["symbol"])
            try:
                stock = intraday.session_bars(intraday._alpaca_bars(stock_client, symbols, pd.Timestamp(f"{day} 09:30", tz=intraday.NEW_YORK).to_pydatetime(),
                                                                    pd.Timestamp(f"{day} 16:00", tz=intraday.NEW_YORK).to_pydatetime(), "sip"), day)
                opening = stock[stock["slot"] == 0].set_index("symbol")["close"].to_dict()
                missing["no stock price"] += len(symbols) - len(opening)
                contracts = contracts_for(trading, symbols, day)
                pairs = straddles.choose(contracts, opening, day)
                missing["no contracts"] += len(opening) - len(pairs)
                if pairs.empty:
                    continue
                legs = option_bars(option_client, list(pairs["call"]) + list(pairs["put"]), day)
            except Exception as error:  # noqa: BLE001 - one bad day must not lose the year
                print(f"  {day}: {str(error)[:200]}", flush=True)
                continue
            traded = set(legs["symbol"])
            missing["no option trades"] += int((~(pairs["call"].isin(traded) & pairs["put"].isin(traded))).sum())
            day_stock = stock.groupby("symbol").agg(stock_open=("open", "first"), stock_high=("high", "max"), stock_low=("low", "min"), stock_close=("close", "last"))
            info = today.set_index("symbol")[["band", "rank", "expected_range", "e0"]]
            pairs = pairs.join(info, on="underlying").join(day_stock, on="underlying")
            pairs["reference"] = pairs["underlying"].map(opening)
            pairs["date"] = day
            picks.append(pairs)
            bars.append(legs)
            if (at + 1) % 50 == 0:
                print(f"  {at + 1} of {len(days)} days; so far {missing}", flush=True)
        if not picks:
            print(f"  nothing for {year}: {missing}")
            continue
        pd.concat(picks, ignore_index=True).to_parquet(os.path.join(OUT_DIR, f"{year}_picks.parquet"), index=False)
        legs = pd.concat(bars, ignore_index=True)
        for column in ["open", "high", "low", "close", "volume"]:
            legs[column] = legs[column].astype("float32")
        legs.to_parquet(os.path.join(OUT_DIR, f"{year}_bars.parquet"), index=False, compression="zstd")
        print(f"  saved {sum(len(p) for p in picks):,} straddles, {len(legs):,} option bars; missing {missing}", flush=True)


def _summary(frame, column):
    by_day = frame.groupby("date")[column].sum()
    years = frame.groupby(frame["date"].str[:4])[column].mean()
    t = float(by_day.mean() / by_day.std() * np.sqrt(len(by_day))) if len(by_day) > 2 and by_day.std() > 0 else float("nan")
    return {"n": int(len(frame)), "mean_pct": round(float(frame[column].mean()) * 100, 2), "median_pct": round(float(frame[column].median()) * 100, 2),
            "won": round(float((frame[column] > 0).mean()) * 100, 1), "t": round(t, 2), "losing_years": int((years < 0).sum()), "years": len(years)}


def analyze():
    files = sorted(f for f in os.listdir(OUT_DIR) if f.endswith("_picks.parquet"))
    picks = pd.concat([pd.read_parquet(os.path.join(OUT_DIR, f)) for f in files], ignore_index=True)
    bars = pd.concat([pd.read_parquet(os.path.join(OUT_DIR, f.replace("_picks", "_bars"))) for f in files], ignore_index=True)
    bars["date"] = bars["date"].astype(str)
    grouped = {key: frame for key, frame in bars.groupby(["date", "symbol"])}
    rows = []
    for p in picks.itertuples():
        call, put = grouped.get((p.date, p.call)), grouped.get((p.date, p.put))
        if call is None or put is None:
            continue
        for rule, (target, stop) in RULES.items():
            result = straddles.trade(call, put, take_profit=target, stop=stop)
            if result is None:
                continue
            entry, exit, slot = result
            row = {"date": p.date, "underlying": p.underlying, "band": p.band, "days_left": p.days_left, "rule": rule,
                   "implied": entry / p.reference, "forecast": p.expected_range, "earnings": p.e0,
                   "realized": abs(p.stock_close / p.reference - 1), "range": p.stock_high / p.stock_low - 1}
            for cost in COSTS:
                row[f"r{int(cost * 100)}"] = exit * (1 - cost) / (entry * (1 + cost)) - 1
            rows.append(row)
    trades = pd.DataFrame(rows)
    trades["expiry"] = np.select([trades["days_left"] == 0, trades["days_left"] <= 2, trades["days_left"] <= 5], ["expiry day", "1-2 days", "3-5 days"], "6+ days")
    # Our forecast next to the option market's: the day's expected high-low range over the straddle's price.
    trades["ratio"] = trades["forecast"] / trades["implied"]
    report = {"stock_days": int(picks.shape[0]), "traded": {}, "by_ratio": {}, "first_day": str(trades["date"].min()), "last_day": str(trades["date"].max())}
    print(f"{len(picks):,} straddles picked, {trades.loc[trades['rule'] == 'hold', 'date'].count():,} with trades in both legs, "
          f"{trades['date'].min()} to {trades['date'].max()}. Returns on the price paid; t by day; spread cost each way.")
    print(f"{'rule':<17}{'expiry':<12}{'band':<12}{'n':>7}{'mean 0':>8}{'mean 2':>8}{'mean 5':>8}{'median 2':>10}{'won 2':>7}{'t 2':>7}{'losing yrs':>11}")
    for (rule, expiry, band), frame in trades.groupby(["rule", "expiry", "band"]):
        out = {f"cost_{int(c * 100)}": _summary(frame, f"r{int(c * 100)}") for c in COSTS}
        report["traded"][f"{rule}|{expiry}|{band}"] = out
        s0, s2, s5 = out["cost_0"], out["cost_2"], out["cost_5"]
        print(f"{rule:<17}{expiry:<12}{band:<12}{s2['n']:>7,}{s0['mean_pct']:>7.1f}%{s2['mean_pct']:>7.1f}%{s5['mean_pct']:>7.1f}%{s2['median_pct']:>9.1f}%{s2['won']:>6.1f}%{s2['t']:>7.2f}{s2['losing_years']:>6} of {s2['years']}")
    hold = trades[trades["rule"] == "hold"].copy()
    print("\nHeld to the close, by our forecast next to the option price (fifths, within each expiry group), 2% each way:")
    for expiry, frame in hold.groupby("expiry"):
        frame = frame.assign(fifth=pd.qcut(frame["ratio"], 5, labels=False, duplicates="drop"))
        cells = []
        for fifth, part in frame.groupby("fifth"):
            s = _summary(part, "r2")
            report["by_ratio"][f"{expiry}|{fifth}"] = {**s, "ratio": round(float(part["ratio"].median()), 2)}
            cells.append(f"{part['ratio'].median():.2f}: {s['mean_pct']:+.1f}% (t {s['t']:+.1f})")
        print(f"  {expiry:<11} " + " | ".join(cells))
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nWrote {OUT_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--start", default="2024-02-01")
    parser.add_argument("--end", default="2099-12-31")
    parser.add_argument("--sample", default=SAMPLE_PATH)
    args = parser.parse_args()
    if args.fetch:
        fetch(pd.read_csv(args.sample, dtype={"for_date": str, "symbol": str, "group": str}), args.start, args.end)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
