"""Daily prices for the stocks the day-trading page watches.

The list is the S&P 500's members: 500 of the most heavily traded US
stocks, so a move in one can be bought and sold without the price paid
eating it. Prices are each day's open, high, low, close and volume from
Yahoo Finance, adjusted for splits and dividends (every price of a day
by the same factor, so a day's own range and its gap from the day before
are unchanged).

One caution the history carries: the list is today's members, looked
back on. A stock that fell out of the index is missing from the past,
so anything measured on this history flatters "buy and hold" a little.
What the page forecasts - how far a stock moves inside a day - is not
that kind of measure."""

import time

import pandas as pd

from mlb_metrics import config

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
# How far outside a day's high-low an open or close may sit and still be
# believed (the opening trades Yahoo leaves out run up to about half a
# percent; anything past 3% is a bad row).
RANGE_REPAIR = 0.03


def yahoo_symbol(symbol):
    """Yahoo writes a share class with a dash: BRK.B is BRK-B there."""
    return str(symbol).strip().upper().replace(".", "-")


def read_universe(source=None):
    """The stocks watched: symbol, name and sector, one row each."""
    table = pd.read_csv(source or config.STOCK_UNIVERSE_URL)
    table = table.rename(columns={"Symbol": "symbol", "Security": "name", "GICS Sector": "sector"})
    table = table[["symbol", "name", "sector"]].dropna(subset=["symbol"])
    table["symbol"] = table["symbol"].astype(str).str.strip().str.upper()
    return table.drop_duplicates("symbol").sort_values("symbol").reset_index(drop=True)


def tidy(frame, symbols, rejects=None):
    """One row per stock per day from Yahoo's wide table (a column for
    each stock and price). Days a stock did not trade, or whose prices
    cannot be right (a high under the low, a price of zero, a close far
    outside the day's range), are left out. `rejects`, a list, is given each stock's latest day when that
    day was left out, with the prices Yahoo sent for it."""
    if frame is None or len(frame) == 0:
        return pd.DataFrame(columns=["date", "symbol"] + PRICE_COLUMNS)
    parts = []
    held = set(frame.columns.get_level_values(0))
    for symbol in symbols:
        key = yahoo_symbol(symbol)
        if key not in held:
            continue
        one = frame[key].rename(columns=str.lower)
        if any(column not in one.columns for column in PRICE_COLUMNS):
            continue
        latest = one[PRICE_COLUMNS].iloc[-1] if len(one) else None
        one = one[PRICE_COLUMNS].dropna()
        good = (one["low"] > 0) & (one["high"] >= one["low"]) & (one["open"] > 0) & (one["close"] > 0) & (one["volume"] > 0)
        # Yahoo's high and low can leave out the opening or closing trade
        # for some hours after the close (an open of 37.00 on a day whose
        # "high" is 36.85). Those trades happened, so the day's range is
        # widened to take them in - unless they sit so far outside it that
        # the row is simply wrong.
        top = one[["open", "close"]].max(axis=1)
        bottom = one[["open", "close"]].min(axis=1)
        good &= (top <= one["high"] * (1 + RANGE_REPAIR)) & (bottom >= one["low"] * (1 - RANGE_REPAIR))
        one = one[good].copy()
        one["high"] = one[["high", "open", "close"]].max(axis=1)
        one["low"] = one[["low", "open", "close"]].min(axis=1)
        if rejects is not None and latest is not None and (one.empty or one.index[-1] != latest.name):
            rejects.append({"symbol": symbol, "date": str(pd.Timestamp(latest.name).date()), **{c: (None if pd.isna(latest[c]) else float(latest[c])) for c in PRICE_COLUMNS}})
        if one.empty:
            continue
        one = one.reset_index().rename(columns={one.index.name or "index": "date"})
        one["date"] = pd.to_datetime(one["date"]).dt.tz_localize(None).dt.normalize()
        one.insert(1, "symbol", symbol)
        parts.append(one)
    if not parts:
        return pd.DataFrame(columns=["date", "symbol"] + PRICE_COLUMNS)
    return pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)


def _yahoo(symbols, **window):
    import yfinance

    return yfinance.download([yahoo_symbol(s) for s in symbols], interval="1d", auto_adjust=True, group_by="ticker",
                             threads=True, progress=False, **window)


def download(symbols, start=None, period=None, batch=50, pause=2.0, tries=3, fetch=_yahoo, log=print, rejects=None):
    """Daily prices for `symbols` since `start` (a date) or over `period`
    (Yahoo's words: "1y", "6mo"). Asked for in batches; a stock a batch
    came back without is asked for again, up to `tries` times, since
    Yahoo turns away requests that come too fast."""
    window = {"start": start} if start else {"period": period or "1y"}
    symbols = list(symbols)
    parts = []
    waiting = symbols
    for attempt in range(tries):
        missed = []
        for at in range(0, len(waiting), batch):
            group = waiting[at:at + batch]
            try:
                got = tidy(fetch(group, **window), group, rejects)
            except Exception as error:  # noqa: BLE001 - one bad batch must not lose the rest
                log(f"  batch of {len(group)} failed: {error}")
                got = tidy(None, group)
            parts.append(got)
            missed += [s for s in group if s not in set(got["symbol"])]
            if pause:
                time.sleep(pause)
        if not missed:
            break
        log(f"  pass {attempt + 1}: {len(missed)} stocks came back empty" + (", asking again" if attempt + 1 < tries else ""))
        waiting = missed
        if pause:
            time.sleep(pause * 5)
    table = pd.concat(parts, ignore_index=True) if parts else tidy(None, [])
    return table.sort_values(["symbol", "date"]).reset_index(drop=True)


def save(table, path):
    out = table.copy()
    for column in ["open", "high", "low", "close"]:
        out[column] = out[column].astype("float32")
    out["volume"] = out["volume"].astype("float64")
    out["symbol"] = out["symbol"].astype("category")
    out.to_parquet(path, index=False, compression="zstd")


def load(path):
    table = pd.read_parquet(path)
    table["symbol"] = table["symbol"].astype(str)
    table["date"] = pd.to_datetime(table["date"])
    for column in PRICE_COLUMNS:
        table[column] = table[column].astype("float64")
    return table.sort_values(["symbol", "date"]).reset_index(drop=True)


def _yahoo_earnings(symbol, limit):
    import yfinance

    return yfinance.Ticker(yahoo_symbol(symbol)).get_earnings_dates(limit=limit)


def earnings_times(symbols, limit=100, pause=0.4, fetch=_yahoo_earnings, log=print):
    """When each stock reported (and is next due to report) its quarterly
    results, as Yahoo lists it: one row per report, with the New York
    clock time, since a report after the close moves the next day's
    trading and one before the open moves the same day's. A stock Yahoo
    gives nothing for is skipped."""
    rows = []
    failed = 0
    for symbol in symbols:
        try:
            table = fetch(symbol, limit)
        except Exception as error:  # noqa: BLE001 - one stock must not lose the rest
            table = None
            if failed < 5:
                log(f"  {symbol}: {error}")
        if table is None or len(table) == 0:
            failed += 1
        else:
            for when in pd.DatetimeIndex(table.index):
                if when.tzinfo is not None:
                    when = when.tz_convert("America/New_York").tz_localize(None)
                rows.append({"symbol": symbol, "reported_at": when.strftime("%Y-%m-%d %H:%M")})
        if pause:
            time.sleep(pause)
    log(f"  report dates for {len(symbols) - failed} of {len(symbols)} stocks")
    return pd.DataFrame(rows, columns=["symbol", "reported_at"]).drop_duplicates().sort_values(["symbol", "reported_at"]).reset_index(drop=True)


REPORT_COLUMNS = ["symbol", "reported_at", "checked_on"]


def reports_due(cache, symbols, today, every=7, near=7):
    """The stocks whose report dates should be looked up again today:
    never looked up, not looked up for `every` days, or with the next
    report inside `near` days (or unknown) and not yet looked up today -
    a date firms up, or moves, as it nears."""
    today = pd.Timestamp(today).normalize()
    checked = {}
    upcoming = {}
    if cache is not None and len(cache):
        checked = pd.to_datetime(cache.groupby("symbol")["checked_on"].max()).to_dict()
        ahead = cache[pd.to_datetime(cache["reported_at"]) >= today]
        upcoming = pd.to_datetime(ahead.groupby("symbol")["reported_at"].min()).to_dict()
    due = []
    for symbol in symbols:
        last = checked.get(symbol)
        if last is None or (today - last).days >= every:
            due.append(symbol)
        elif last < today and (symbol not in upcoming or (upcoming[symbol].normalize() - today).days <= near):
            due.append(symbol)
    return due


def refresh_reports(cache, symbols, today, keep_days=500, fetch=None, log=print):
    """`cache` with the due stocks' report dates looked up again. A
    stock Yahoo gives nothing for keeps what it had."""
    today = pd.Timestamp(today).normalize()
    cache = pd.DataFrame(columns=REPORT_COLUMNS) if cache is None else cache[REPORT_COLUMNS].copy()
    due = reports_due(cache, symbols, today)
    if due:
        log(f"Looking up report dates for {len(due)} stocks...")
        fresh = earnings_times(due, limit=12, log=log) if fetch is None else earnings_times(due, limit=12, pause=0, fetch=fetch, log=log)
        fresh["checked_on"] = today.strftime("%Y-%m-%d")
        cache = pd.concat([cache[~cache["symbol"].isin(set(fresh["symbol"]))], fresh], ignore_index=True)
    recent = pd.to_datetime(cache["reported_at"]) >= today - pd.Timedelta(days=keep_days)
    return cache[recent & cache["symbol"].isin(set(symbols))].sort_values(["symbol", "reported_at"]).reset_index(drop=True)
