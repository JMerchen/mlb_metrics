"""Buying a straddle - a call and a put at the same strike - in the
morning and selling it later the same day: a bet that a stock moves,
whichever way. It pays when the stock moves further than the options'
price already allows for, so the test is whether our range forecast
knows something the option market does not.

Contracts and prices come from Alpaca (the option contract list and
five-minute option bars, which are built from trades: there are no
historical bid and ask prices, so the cost of crossing the spread is an
assumption, given at several levels). scripts/backtest_straddles.py
fetches and replays."""

import numpy as np
import pandas as pd

ENTRY_SLOT = 1          # the 9:35-9:40 bar: the opening minutes' quotes are the widest
LAST_ENTRY_SLOT = 5     # no trade in either leg by 10:00: no entry (option trades are sparse early)
EXIT_SLOT = 77          # the last bar, 3:55-4:00
STALE_SLOTS = 6         # an exit price older than 30 minutes is not used


def choose(contracts, reference, day):
    """For each stock, the at-the-money call and put of the nearest
    expiry on or after `day`. `contracts` has underlying, symbol, type
    ("call"/"put"), strike and expiration; `reference` maps a stock to
    its price at the open. Returns underlying, expiration, strike,
    call, put, days_left."""
    if contracts is None or len(contracts) == 0:
        return pd.DataFrame(columns=["underlying", "expiration", "strike", "call", "put", "days_left"])
    day = pd.Timestamp(day).normalize()
    c = contracts.copy()
    c["expiration"] = pd.to_datetime(c["expiration"])
    c = c[(c["expiration"] >= day) & c["underlying"].isin(reference.keys())]
    rows = []
    for stock, group in c.groupby("underlying"):
        nearest = group[group["expiration"] == group["expiration"].min()]
        pairs = nearest.pivot_table(index="strike", columns="type", values="symbol", aggfunc="first")
        if "call" not in pairs or "put" not in pairs:
            continue
        pairs = pairs.dropna()
        if pairs.empty:
            continue
        strike = pairs.index[np.argmin(np.abs(pairs.index.to_numpy(dtype=float) - reference[stock]))]
        expiration = nearest["expiration"].iloc[0]
        rows.append({"underlying": stock, "expiration": expiration.strftime("%Y-%m-%d"), "strike": float(strike),
                     "call": pairs.loc[strike, "call"], "put": pairs.loc[strike, "put"],
                     "days_left": int(np.busday_count(day.date(), expiration.date()))})
    return pd.DataFrame(rows)


def leg_prices(bars):
    """One leg's five-minute bars -> its last traded price at the end of
    every slot (carried forward), and the slot each price is from."""
    price = np.full(78, np.nan)
    when = np.full(78, -1)
    for row in bars.sort_values("slot").itertuples():
        if 0 <= row.slot < 78:
            price[int(row.slot)] = row.close
            when[int(row.slot)] = int(row.slot)
    price = pd.Series(price).ffill().to_numpy()
    when = pd.Series(np.where(when < 0, np.nan, when)).ffill().to_numpy()
    return price, when


def first_trade(bars, start, last):
    rows = bars[(bars["slot"] >= start) & (bars["slot"] <= last)].sort_values("slot")
    return None if rows.empty else float(rows["open"].iloc[0])


def trade(call_bars, put_bars, take_profit=None, stop=None):
    """Buy both legs at their first trade from 9:35 (by 10:00). Once the
    pair's last traded value is up `take_profit` or down `stop` (both as
    fractions of what it cost), sell at the next slot in which both legs
    trade - not at the price that set it off, since one stray trade at
    the ask can show a gain that was never there to sell into. Otherwise
    sell at the last trade of the day. Returns (entry, exit, exit slot)
    or None when either leg did not trade when it had to."""
    call_in, put_in = first_trade(call_bars, ENTRY_SLOT, LAST_ENTRY_SLOT), first_trade(put_bars, ENTRY_SLOT, LAST_ENTRY_SLOT)
    if call_in is None or put_in is None or call_in + put_in <= 0:
        return None
    entry = call_in + put_in
    call, call_when = leg_prices(call_bars)
    put, put_when = leg_prices(put_bars)
    start = max(ENTRY_SLOT, int(min(call_bars.loc[call_bars["slot"] >= ENTRY_SLOT, "slot"].min(), put_bars.loc[put_bars["slot"] >= ENTRY_SLOT, "slot"].min())))
    for slot in range(start + 1, EXIT_SLOT + 1):
        if np.isnan(call[slot]) or np.isnan(put[slot]):
            continue
        fresh = slot - call_when[slot] <= STALE_SLOTS and slot - put_when[slot] <= STALE_SLOTS
        value = call[slot] + put[slot]
        hit = (take_profit is not None and value >= entry * (1 + take_profit)) or (stop is not None and value <= entry * (1 - stop))
        if fresh and hit:
            for later in range(slot + 1, EXIT_SLOT + 1):
                if call_when[later] == later and put_when[later] == later:
                    return entry, call[later] + put[later], later
            break
    if np.isnan(call[EXIT_SLOT]) or np.isnan(put[EXIT_SLOT]):
        return None
    if EXIT_SLOT - call_when[EXIT_SLOT] > STALE_SLOTS or EXIT_SLOT - put_when[EXIT_SLOT] > STALE_SLOTS:
        return None
    return entry, call[EXIT_SLOT] + put[EXIT_SLOT], EXIT_SLOT
