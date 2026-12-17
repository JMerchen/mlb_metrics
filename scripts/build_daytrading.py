"""Builds today's day-trading list (src/mlb_metrics/daytrading.py has the
method): the stocks likeliest to make a big range in the next session.

Writes
  docs/daytrading/todaysstocks.csv   the list, for trading programs
  docs/daytrading/todaysstocks       the same file without the ending
  docs/data/daytrading.json          the list and its charts, for the page
  data/predictions/daytrading_log.csv  every list published, graded once played
  data/raw/stocks/earnings.csv       the report dates looked up so far
  data/raw/stocks/universe.csv       the stocks watched

Run before the 4 PM close in New York, it forecasts today from prices
through yesterday; run after 6 PM, the next trading day; in between it
writes nothing, since today is over and its final prices are not all in. It stops without writing if Yahoo's prices are stale or
have holes, so a trading program never reads yesterday's list as today's
(the list also carries its day in `for_date` - check it).

Usage:
  python scripts/build_daytrading.py [--prices history.parquet] [--no-report-lookup]
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, daytrading, stock_data  # noqa: E402

CHART_DAYS = 90
MARKET_DAYS = 250


def read_universe(raw_dir):
    """The watch list from its source, or the last copy saved if the
    source cannot be reached."""
    saved = os.path.join(raw_dir, "universe.csv")
    try:
        universe = stock_data.read_universe()
        if len(universe) < 400:
            raise ValueError(f"only {len(universe)} stocks listed")
        universe.to_csv(saved, index=False)
    except Exception as error:  # noqa: BLE001
        if not os.path.exists(saved):
            raise
        print(f"Watch list unreachable ({error}); using the saved copy.")
        universe = pd.read_csv(saved)
    return universe


def page_data(forecasts, listed, model, now, log):
    """What the page draws: both lists, each listed stock's last months of
    forecast against what happened, and the same for the typical stock."""
    played = forecasts.dropna(subset=["next_range"])
    days = sorted(played["for_date"].unique())
    stocks = []
    for row in listed.itertuples():
        past = played[(played["symbol"] == row.symbol) & (played["for_date"] >= days[-min(CHART_DAYS, len(days))])]
        month = float(np.exp(np.exp(row.llr22)) - 1.0)                      # the stock's average day over the last month
        stocks.append({
            "rank": None if pd.isna(row.rank) else int(row.rank), "in_play_rank": None if pd.isna(row.in_play_rank) else int(row.in_play_rank),
            "list": row.list, "month": round(float(month) * 100, 2), "vs_month": round(float(row.expected_range / month), 2), "symbol": row.symbol, "name": row.name if isinstance(row.name, str) else row.symbol,
            "sector": row.sector if isinstance(row.sector, str) else "",
            "confidence": round(row.confidence * 100, 1), "expected": round(row.expected_range * 100, 2),
            "low": round(row.range_low * 100, 2), "high": round(row.range_high * 100, 2),
            "usual": round(row.usual_range * 100, 2), "earnings": bool(row.e0 == 1.0),
            "stop": round(row.stop_guide * 100, 2), "target": round(row.target_guide * 100, 2), "size": round(row.size_weight, 2),
            "dollar_volume_m": int(round(row.dollar_volume_22 / 1e6)), "close": round(row.close, 2),
            "history": [[pd.Timestamp(d).strftime("%Y-%m-%d"), round(a * 100, 2), round(f * 100, 2), int(e)]
                        for d, a, f, e in zip(past["for_date"], past["next_range"], past["expected_range"], past["e0"])],
        })
    recent = played[played["for_date"] >= days[-min(MARKET_DAYS, len(days))]].groupby("for_date").agg(actual=("next_range", "median"), expected=("expected_range", "median"))
    latest = forecasts[forecasts["date"] == forecasts["date"].max()]
    return {
        "for_date": pd.Timestamp(listed["for_date"].iloc[0]).strftime("%Y-%m-%d"),
        "prices_through": forecasts["date"].max().strftime("%Y-%m-%d"),
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "big_range_pct": config.DAYTRADING_BIG_RANGE * 100,
        "watched": int(latest["symbol"].nunique()),
        "likely": int((latest["confidence"] >= 0.5).sum()),
        "typical": {"expected": round(float(latest["expected_range"].median()) * 100, 2), "usual": round(float(latest["usual_range"].median()) * 100, 2)},
        "list_expected": round(float(listed.loc[listed["rank"].notna(), "expected_range"].mean()) * 100, 2),
        "movers_count": int(listed["rank"].notna().sum()),
        "in_play_count": int(listed["in_play_rank"].notna().sum()),
        "stop_share": model["stop_share"], "target_share": model["target_share"],
        "model_trained_through": model["trained_through"],
        "stocks": stocks,
        "market": [[pd.Timestamp(d).strftime("%Y-%m-%d"), round(a * 100, 2), round(e * 100, 2)] for d, a, e in zip(recent.index, recent["actual"], recent["expected"])],
        "record": daytrading.record(log),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.STOCK_RAW_DATA_DIR)
    parser.add_argument("--data-dir", default="docs/data")
    parser.add_argument("--feed-dir", default="docs/daytrading")
    parser.add_argument("--model-path", default=config.DAYTRADING_MODEL_PATH)
    parser.add_argument("--log-path", default=config.DAYTRADING_LOG_PATH)
    parser.add_argument("--prices", default=None, help="a saved price history to use in place of a download")
    parser.add_argument("--no-report-lookup", action="store_true", help="use the report dates on file as they are")
    parser.add_argument("--now", default=None, help="the New York time to run as (for testing)")
    args = parser.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)
    os.makedirs(args.feed_dir, exist_ok=True)
    now = pd.Timestamp(args.now, tz="America/New_York") if args.now else pd.Timestamp.now(tz="America/New_York")
    today = now.tz_localize(None).normalize()

    with open(args.model_path) as f:
        model = json.load(f)
    universe = read_universe(args.raw_dir)
    rejects = []
    if args.prices:
        prices = stock_data.load(args.prices)
        prices = prices[prices["symbol"].isin(set(universe["symbol"])) & (prices["date"] >= prices["date"].max() - pd.DateOffset(years=2))]
    else:
        print(f"Asking Yahoo for two years of {len(universe)} stocks...")
        prices = stock_data.download(universe["symbol"], period="2y", rejects=rejects)
    # A bar for today is half a day before the close, and for a while
    # after it Yahoo has the final one for only some stocks.
    if now.hour < 18:
        prices = prices[prices["date"] < today]
    got = prices["symbol"].nunique()
    if got < 0.9 * len(universe):
        raise SystemExit(f"Only {got} of {len(universe)} stocks have prices - not publishing a list with holes in it.")
    last = prices["date"].max()
    on_last = prices.loc[prices["date"] == last, "symbol"].nunique()
    if on_last < 0.97 * got:
        for row in rejects[:40]:
            print(f"  left out: {row}")
        raise SystemExit(f"Only {on_last} of {got} stocks have a price for {last:%Y-%m-%d} - the day's data is not all in.")
    for_date = daytrading.sessions_after(last, 1)[0]
    if for_date < today:
        raise SystemExit(f"Prices stop at {last:%Y-%m-%d}; the list would be for {for_date:%Y-%m-%d}, which is past. Not publishing.")
    # Between the 4 PM close and 6 PM the list would be for a session
    # already over, and tomorrow's cannot be made until today's final
    # prices are in.
    if for_date == today and now.hour >= 16:
        raise SystemExit(f"Today's session is over and its final prices are not all in until about 6 PM New York time. Run again then for {daytrading.sessions_after(today, 1)[0]:%Y-%m-%d}'s list.")
    # GitHub starts scheduled runs hours late at times. Once the session is
    # under way, a list already published for it stays as it is: a program
    # may be trading from it, and the log grades the list read before the open.
    published = os.path.join(args.feed_dir, "todaysstocks.csv")
    if for_date == today and now.hour * 60 + now.minute >= 9 * 60 + 30 and os.path.exists(published):
        if set(pd.read_csv(published, usecols=["for_date"])["for_date"].astype(str)) == {f"{today:%Y-%m-%d}"}:
            print(f"The list for {today:%Y-%m-%d} was published before the open; the session has started, so it is left as it is.")
            return

    reports_path = os.path.join(args.raw_dir, "earnings.csv")
    reports = pd.read_csv(reports_path) if os.path.exists(reports_path) else None
    if not args.no_report_lookup:
        reports = stock_data.refresh_reports(reports, list(universe["symbol"]), today)
        reports.to_csv(reports_path, index=False)

    forecasts = daytrading.forecast(daytrading.features(prices, reports), model)
    listed = daytrading.todays_list(forecasts, universe, model)
    if listed["rank"].notna().sum() < config.DAYTRADING_LIST_SIZE:
        raise SystemExit(f"Only {int(listed['rank'].notna().sum())} stocks could be forecast.")
    feed = daytrading.csv_table(listed, now.strftime("%Y-%m-%dT%H:%M:%S%z"))
    path = os.path.join(args.feed_dir, "todaysstocks.csv")
    feed.to_csv(path, index=False)
    shutil.copyfile(path, os.path.join(args.feed_dir, "todaysstocks"))

    log = pd.read_csv(args.log_path) if os.path.exists(args.log_path) else None
    log = daytrading.update_log(log, feed, prices)
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
    log.to_csv(args.log_path, index=False)

    with open(os.path.join(args.data_dir, "daytrading.json"), "w") as f:
        json.dump(page_data(forecasts, listed, model, now, log), f, separators=(",", ":"))

    top = feed.iloc[0]
    print(f"Wrote the lists for {for_date:%a %Y-%m-%d} from prices through {last:%Y-%m-%d}: {int(feed['rank'].notna().sum())} movers and "
          f"{int(feed['in_play_rank'].notna().sum())} in play ({len(feed)} stocks), "
          f"top {top['symbol']} {top['confidence']}% for a {top['expected_range_pct']}% range; "
          f"{int((feed['earnings_day'] == 'yes').sum())} report today.")
    done = daytrading.record(log)
    if done["picks"]:
        print(f"Record so far: {done['picks']} picks over {done['days']} days, said {done['said']}% -> {done['happened']}%.")


if __name__ == "__main__":
    main()
