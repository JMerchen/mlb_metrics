"""Five-minute prices for the day-trading list's stocks, and a replay of
long-only intraday strategies on them.

Daily prices say how far a stock moved in a day but not in what order,
so a strategy that waits for something to happen during the session -
an opening range breakout, a stop - cannot be tested on them. This
fetches each session's five-minute bars from Alpaca's market data API
(keys in ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY; a paper-trading
account's keys work) and replays strategies bar by bar.

Every fill is taken the way that is worse for us when a bar cannot say
what came first: a bar that reaches both the entry and the stop counts
as stopped, and a stop that the price jumps through fills at the bar's
open, not the stop."""

import datetime as dt

import numpy as np
import pandas as pd

NEW_YORK = "America/New_York"
BAR_MINUTES = 5
BAR_COLUMNS = ["date", "symbol", "slot", "open", "high", "low", "close", "volume"]


# ---- fetching ----

def _client():
    import os

    from alpaca.data.historical import StockHistoricalDataClient

    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not set - add them as the repository's Actions secrets.")
    return StockHistoricalDataClient(key, secret)


def _alpaca_bars(client, symbols, start, end, feed):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    request = StockBarsRequest(symbol_or_symbols=list(symbols), start=start, end=end, timeframe=TimeFrame(BAR_MINUTES, TimeFrameUnit.Minute),
                               adjustment=Adjustment.RAW, feed=DataFeed(feed))
    frame = client.get_stock_bars(request).df
    return frame.reset_index() if frame is not None and len(frame) else pd.DataFrame()


def session_bars(raw, day):
    """Alpaca's bars (symbol, timestamp in UTC, prices) for one day, cut to
    the regular session (9:30 to 4:00 New York time) and numbered by
    five-minute slot from the open (0 is 9:30-9:35)."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=BAR_COLUMNS)
    out = raw.copy()
    stamp = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(NEW_YORK)
    minutes = stamp.dt.hour * 60 + stamp.dt.minute - (9 * 60 + 30)
    out = out[(minutes >= 0) & (minutes < 390) & (stamp.dt.date == pd.Timestamp(day).date())].copy()
    out["slot"] = (minutes[out.index] // BAR_MINUTES).astype(int)
    out["date"] = pd.Timestamp(day).strftime("%Y-%m-%d")
    for column in ["open", "high", "low", "close", "volume"]:
        out[column] = out[column].astype(float)
    return out[BAR_COLUMNS].sort_values(["symbol", "slot"]).reset_index(drop=True)


def fetch_days(days, feed="sip", client=None, fetch=None, log=print):
    """Five-minute session bars for each (day, symbols) in `days`. On the
    free data plan the consolidated feed ("sip") may be refused for some
    stretches; the exchange-only feed ("iex", a few percent of trading)
    is then used, and the feed is recorded on every row."""
    fetch = fetch or _alpaca_bars
    client = client if client is not None or fetch is not _alpaca_bars else _client()
    parts, used = [], {}
    for at, (day, symbols) in enumerate(days):
        start = pd.Timestamp(f"{day} 09:30", tz=NEW_YORK)
        end = pd.Timestamp(f"{day} 16:00", tz=NEW_YORK)
        got, source = None, feed
        for source in ([feed, "iex"] if feed != "iex" else ["iex"]):
            try:
                got = fetch(client, symbols, start.to_pydatetime(), end.to_pydatetime(), source)
                break
            except Exception as error:  # noqa: BLE001 - say why, then try the other feed
                if source == "iex":
                    log(f"  {day}: no bars ({error})")
                elif not used.get(("warned", source)):
                    log(f"  {day}: {source} refused ({str(error)[:160]}); using iex")
                    used[("warned", source)] = True
        bars = session_bars(got, day)
        bars["feed"] = source
        used[source] = used.get(source, 0) + 1
        parts.append(bars)
        if log and (at + 1) % 100 == 0:
            log(f"  {at + 1} of {len(days)} days")
    log(f"  days by feed: { {k: v for k, v in used.items() if not isinstance(k, tuple)} }")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BAR_COLUMNS + ["feed"])


# ---- replaying strategies ----

def hold(day_bars):
    """Buy at the session's first trade, sell at its last: (entry, exit)."""
    return float(day_bars["open"].iloc[0]), float(day_bars["close"].iloc[-1])


def opening_range_breakout(day_bars, minutes, stop="low", last_entry_slot=None, target_r=None):
    """Long only. The opening range is the high and low of the first
    `minutes`. Buy when a later bar trades above its high - at the high,
    or the bar's open if it opened above - with a stop at the range's low
    ("low") or middle ("mid"), and if `target_r` is given a target that
    many times the risk above the entry; otherwise hold to the close. A
    bar that reaches both the stop and the target counts as stopped.
    Returns (entry, exit, risk per share) or None when there was no
    breakout."""
    first = minutes // BAR_MINUTES
    rows = day_bars.sort_values("slot")
    opening = rows[rows["slot"] < first]
    later = rows[rows["slot"] >= first]
    if opening.empty or later.empty:
        return None
    top, bottom = float(opening["high"].max()), float(opening["low"].min())
    level = bottom if stop == "low" else (top + bottom) / 2
    if last_entry_slot is not None:
        later_entry = later[later["slot"] <= last_entry_slot]
    else:
        later_entry = later
    broke = later_entry[later_entry["high"] > top]
    if broke.empty:
        return None
    bar = broke.iloc[0]
    entry = max(top, float(bar["open"]))
    risk = entry - level
    if risk <= 0:
        return None
    # The breakout bar itself: if it also reached the stop, count it stopped.
    if float(bar["low"]) <= level:
        return entry, level, risk
    target = entry + target_r * risk if target_r else None
    for row in later[later["slot"] > bar["slot"]].itertuples():
        if row.low <= level:
            return entry, min(level, float(row.open)), risk
        if target is not None and row.high >= target:
            return entry, max(target, float(row.open)), risk
    return entry, float(rows["close"].iloc[-1]), risk


def returns(entry, exit, cost_bps):
    """A long trade's return after `cost_bps` each way."""
    return exit / entry - 1.0 - 2 * cost_bps / 1e4


def _t(values):
    return float(values.mean() / values.std() * np.sqrt(len(values))) if len(values) > 2 and values.std() > 0 else float("nan")


def summarize(trades, cost_bps=(0, 3, 5)):
    """Trades (for_date, gross return, size weight) -> what they made.

    Judged as a program trades: the same money in every trade, so a day's
    result is the sum of its trades. `t` is that daily result's mean over
    its spread (above 2 is hard to get by luck). The per-trade average
    alone misleads here: on a strong morning many stocks break out at
    once, so a handful of market-wide days can carry it - `best10_share`
    is how much of the total the ten best days made (over 1 means the
    rest lost money). `per_day_bps` averages each day's trades instead,
    every day counting the same."""
    if trades is None or len(trades) == 0:
        return {"trades": 0}
    out = {"trades": int(len(trades)), "days": int(trades["for_date"].nunique()), "won": round(float((trades["gross"] > 0).mean()) * 100, 1)}
    for cost in cost_bps:
        net = trades["gross"] - 2 * cost / 1e4
        total = net.groupby(trades["for_date"]).sum()
        average = net.groupby(trades["for_date"]).mean()
        years = net.groupby(pd.to_datetime(trades["for_date"]).dt.year).mean()
        best = float(total.nlargest(10).sum() / total.sum()) if total.sum() > 0 else None
        out[f"cost_{cost}"] = {"per_trade_bps": round(float(net.mean()) * 1e4, 1), "median_bps": round(float(net.median()) * 1e4, 1),
                               "t": round(_t(total), 2), "per_day_bps": round(float(average.mean()) * 1e4, 1),
                               "best10_share": None if best is None else round(best, 2),
                               "years": {int(y): round(float(v) * 1e4, 1) for y, v in years.items()}, "losing_years": int((years < 0).sum())}
    return out
