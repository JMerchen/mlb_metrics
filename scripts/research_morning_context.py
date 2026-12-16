"""What a trader knows by 9:15 that the night-before list does not: how
each stock traded after the last close and before the open, and what news
came out about it overnight. This fetches it for every day and stock the
day-trading page watches (plus SPY, QQQ and IWM for the market as a
whole) so that scripts/backtest_morning_context.py can test whether a
morning refresh of the list would pick better stocks.

From Alpaca (keys in ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY):
  - hourly bars from 3 PM the day before to 9:00, and one 15-minute bar
    for 9:00-9:15 (split-adjusted; an hourly bar starting at 9:00 would
    run past the 9:30 open): the last regular-session hour gives the
    close; after-hours and premarket give the overnight move, its range
    and its volume, all known by 9:15.
  - news (Benzinga, through Alpaca) published from 4 PM the day before to
    9:15, with the stocks each story is tagged with and its headline.

Writes data/raw/stocks/morning/<year>_bars.parquet and <year>_news.parquet.

Usage:
  python scripts/research_morning_context.py [--start 2019-01-02] [--end 2026-12-31]
"""

import argparse
import datetime as dt
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, daytrading, intraday  # noqa: E402

OUT_DIR = os.path.join(config.STOCK_RAW_DATA_DIR, "morning")
MARKET = ["SPY", "QQQ", "IWM"]


def sessions(start, end):
    day, out = pd.Timestamp(start).date(), []
    while day <= pd.Timestamp(end).date():
        if daytrading.is_session(day):
            out.append(day)
        day += dt.timedelta(days=1)
    return out


def _clients():
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.historical.news import NewsClient

    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not set - add them as the repository's Actions secrets.")
    return StockHistoricalDataClient(key, secret), NewsClient(key, secret, raw_data=True)


def overnight_bars(client, symbols, previous, day):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    def fetch(start, end, timeframe):
        frame = client.get_stock_bars(StockBarsRequest(symbol_or_symbols=list(symbols), start=pd.Timestamp(start, tz=intraday.NEW_YORK).to_pydatetime(),
                                                       end=pd.Timestamp(end, tz=intraday.NEW_YORK).to_pydatetime(), timeframe=timeframe,
                                                       adjustment=Adjustment.SPLIT, feed=DataFeed.SIP)).df
        return frame.reset_index() if frame is not None and len(frame) else pd.DataFrame()

    # Bars are labeled by their start: the last hourly bar wanted starts at
    # 8:00, the last quarter-hour bar at 9:00.
    parts = [fetch(f"{previous} 15:00", f"{day} 08:59:59", TimeFrame.Hour), fetch(f"{day} 09:00", f"{day} 09:14:59", TimeFrame(15, TimeFrameUnit.Minute))]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame()
    frame = pd.concat(parts, ignore_index=True)
    stamp = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(intraday.NEW_YORK)
    frame["date"] = str(day)
    frame["hour"] = stamp.dt.strftime("%m-%d %H:%M")
    frame["part"] = [("close" if s.date() == previous and s.hour == 15 else "after" if s.date() == previous else "pre") for s in stamp]
    return frame[["date", "symbol", "hour", "part", "open", "high", "low", "close", "volume"]]


def overnight_news(client, symbols, previous, day):
    from alpaca.data.requests import NewsRequest

    start = pd.Timestamp(f"{previous} 16:00", tz=intraday.NEW_YORK).to_pydatetime()
    end = pd.Timestamp(f"{day} 09:15", tz=intraday.NEW_YORK).to_pydatetime()
    rows = []
    for at in range(0, len(symbols), 150):
        raw = client.get_news(NewsRequest(symbols=",".join(symbols[at:at + 150]), start=start, end=end, limit=50, include_content=False))
        for story in (raw.get("news") if isinstance(raw, dict) else raw) or []:
            rows.append({"date": str(day), "id": story["id"], "created_at": story["created_at"], "symbols": ",".join(story.get("symbols") or []),
                         "headline": story.get("headline", ""), "source": story.get("source", "")})
    return pd.DataFrame(rows).drop_duplicates("id") if rows else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2019-01-02")
    parser.add_argument("--end", default="2099-12-31")
    parser.add_argument("--universe", default=os.path.join(config.STOCK_RAW_DATA_DIR, "universe.csv"))
    args = parser.parse_args()
    stocks, news_client = _clients()
    symbols = sorted(pd.read_csv(args.universe)["symbol"].astype(str)) + MARKET
    days = sessions(args.start, min(pd.Timestamp(args.end), pd.Timestamp.today()).strftime("%Y-%m-%d"))
    os.makedirs(OUT_DIR, exist_ok=True)
    for year in sorted({d.year for d in days}):
        bars, news, failed = [], [], 0
        mine = [d for d in days if d.year == year]
        print(f"{year}: {len(mine)} days", flush=True)
        for at, day in enumerate(mine):
            previous = daytrading.sessions_after(day - dt.timedelta(days=7), 10)
            previous = max(p.date() for p in previous if p.date() < day)
            try:
                bars.append(overnight_bars(stocks, symbols, previous, day))
                news.append(overnight_news(news_client, symbols, previous, day))
            except Exception as error:  # noqa: BLE001 - one bad day must not lose the year
                failed += 1
                if failed <= 5:
                    print(f"  {day}: {str(error)[:200]}", flush=True)
            if (at + 1) % 50 == 0:
                print(f"  {at + 1} of {len(mine)} days, {sum(len(b) for b in bars):,} bars, {sum(len(n) for n in news):,} stories", flush=True)
        bars = [b for b in bars if len(b)]
        news = [n for n in news if len(n)]
        bars = pd.concat(bars, ignore_index=True) if bars else pd.DataFrame()
        news = pd.concat(news, ignore_index=True) if news else pd.DataFrame()
        if bars.empty:
            print(f"  nothing for {year} ({failed} days failed)")
            continue
        for column in ["open", "high", "low", "close", "volume"]:
            bars[column] = bars[column].astype("float32")
        bars.to_parquet(os.path.join(OUT_DIR, f"{year}_bars.parquet"), index=False, compression="zstd")
        if len(news):
            news.to_parquet(os.path.join(OUT_DIR, f"{year}_news.parquet"), index=False, compression="zstd")
        print(f"  saved {len(bars):,} bars for {bars['symbol'].nunique()} symbols, {len(news):,} stories; {failed} days failed", flush=True)


if __name__ == "__main__":
    main()
