"""Tests for src/mlb_metrics/straddles.py: picking the contracts and
replaying a straddle bought in the morning and sold the same day."""

import pandas as pd
import pytest

from mlb_metrics import straddles


def _legs(rows):
    return pd.DataFrame([{"slot": s, "open": o, "close": c} for s, o, c in rows])


def test_the_at_the_money_pair_of_the_nearest_expiry_is_chosen():
    contracts = pd.DataFrame([
        {"underlying": "AAA", "symbol": f"AAA{e}{t[0].upper()}{k}", "type": t, "strike": k, "expiration": e}
        for e in ["2026-12-14", "2026-12-18", "2026-12-24"] for k in [95.0, 100.0, 105.0] for t in ["call", "put"]
    ] + [{"underlying": "BBB", "symbol": "BBBC10", "type": "call", "strike": 10.0, "expiration": "2026-12-18"}])   # no put: skipped
    chosen = straddles.choose(contracts, {"AAA": 103.4, "BBB": 10.0}, "2026-12-15")
    assert list(chosen["underlying"]) == ["AAA"]
    row = chosen.iloc[0]
    assert (row["expiration"], row["strike"], row["call"], row["put"], row["days_left"]) == ("2026-12-18", 105.0, "AAA2026-12-18C105.0", "AAA2026-12-18P105.0", 3)
    assert straddles.choose(contracts, {"AAA": 99.0}, "2026-12-18").iloc[0]["days_left"] == 0             # expiry day
    assert straddles.choose(None, {}, "2026-12-15").empty


def test_held_to_the_close_it_buys_at_the_first_trades_after_935_and_sells_at_the_last():
    # (Entry may wait for a leg's first trade until the 9:55-10:00 bar.)
    call = _legs([(0, 9.0, 9.0), (1, 2.0, 2.1), (40, 2.5, 2.6), (77, 3.0, 3.2)])
    put = _legs([(2, 1.5, 1.4), (40, 1.0, 0.9), (76, 0.5, 0.4)])
    assert straddles.trade(call, put) == (3.5, pytest.approx(3.6), 77)       # 2.0 + 1.5 in; 3.2 + 0.4 out


def test_a_take_profit_sells_at_the_next_slot_both_legs_trade_after_it_is_reached():
    call = _legs([(1, 2.0, 2.0), (10, 2.6, 2.7), (20, 3.5, 3.6), (22, 3.0, 3.0), (23, 3.2, 3.3), (77, 1.0, 1.0)])
    put = _legs([(1, 2.0, 2.0), (10, 1.8, 1.8), (20, 1.7, 1.6), (23, 1.5, 1.5), (77, 3.0, 3.1)])
    entry, exit, slot = straddles.trade(call, put, take_profit=0.25)
    assert (entry, slot) == (4.0, 23) and exit == pytest.approx(4.8)      # up 30% at 20; sold at 23, the next slot both traded
    entry, exit, slot = straddles.trade(call, put, stop=0.5)
    assert slot == 77
    # Reached, but neither leg trades together again: held to the close.
    lonely = _legs([(1, 2.0, 2.0), (20, 3.5, 3.6), (77, 2.0, 2.0)])
    other = _legs([(1, 2.0, 2.0), (20, 1.7, 1.6), (76, 2.0, 2.1)])
    assert straddles.trade(lonely, other, take_profit=0.25)[2] == 77


def test_no_trade_when_a_leg_does_not_trade_in_time_or_its_last_price_is_stale():
    late = _legs([(6, 2.0, 2.0), (77, 2.0, 2.0)])
    ok = _legs([(1, 2.0, 2.0), (77, 2.0, 2.0)])
    assert straddles.trade(late, ok) is None                               # no trade by 10:00
    stale = _legs([(1, 2.0, 2.0), (60, 2.0, 2.2)])                          # last trade 85 minutes before the close
    assert straddles.trade(stale, ok) is None
