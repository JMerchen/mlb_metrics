"""Tests for src/mlb_metrics/intraday.py: session bars and the bar-by-bar
replay of long-only strategies."""

import numpy as np
import pandas as pd
import pytest

from mlb_metrics import intraday


def _bars(rows):
    """(slot, open, high, low, close) -> one stock's session."""
    return pd.DataFrame([{"slot": s, "open": o, "high": h, "low": l, "close": c, "volume": 1000} for s, o, h, l, c in rows])


def test_alpacas_bars_are_cut_to_the_regular_session_and_numbered_from_the_open():
    raw = pd.DataFrame({"symbol": ["AAA"] * 4, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100,
                        "timestamp": pd.to_datetime(["2026-12-15 14:25", "2026-12-15 14:30", "2026-12-15 14:45", "2026-12-15 21:00"], utc=True)})
    bars = intraday.session_bars(raw, "2026-12-15")
    assert list(bars["slot"]) == [0, 3]                                      # 9:30 and 9:45 New York; 9:25 and 4:00 PM are outside
    assert list(bars.columns) == intraday.BAR_COLUMNS and set(bars["date"]) == {"2026-12-15"}
    summer = raw.assign(timestamp=pd.to_datetime(["2026-07-15 13:30", "2026-07-15 13:35", "2026-07-15 19:55", "2026-07-15 20:00"], utc=True))
    assert list(intraday.session_bars(summer, "2026-07-15")["slot"]) == [0, 1, 77]   # daylight time: the open is 13:30 UTC
    assert intraday.session_bars(None, "2026-12-15").empty


def test_hold_buys_the_first_trade_and_sells_the_last():
    assert intraday.hold(_bars([(0, 10, 10.5, 9.8, 10.2), (1, 10.2, 10.4, 10.0, 10.3), (77, 10.3, 10.6, 10.3, 10.5)])) == (10, 10.5)


def test_a_breakout_buys_above_the_opening_range_and_holds_to_the_close():
    day = _bars([(0, 10.0, 10.2, 9.9, 10.1), (1, 10.1, 10.3, 10.0, 10.2), (2, 10.2, 10.25, 10.1, 10.2),    # range 9.9-10.3
                 (3, 10.2, 10.5, 10.15, 10.4), (4, 10.4, 10.8, 10.35, 10.7), (77, 10.7, 10.9, 10.6, 10.8)])
    entry, exit, risk = intraday.opening_range_breakout(day, 15)
    assert (entry, exit) == (10.3, 10.8) and risk == pytest.approx(0.4)
    mid = intraday.opening_range_breakout(day, 15, stop="mid")
    assert mid[2] == pytest.approx(0.2)


def test_a_bar_that_opens_above_the_range_fills_at_its_open():
    day = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.6, 10.7, 10.5, 10.6), (77, 10.6, 10.6, 10.4, 10.5)])
    assert intraday.opening_range_breakout(day, 5)[:2] == (10.6, 10.5)


def test_no_breakout_no_trade_and_late_breakouts_can_be_ruled_out():
    flat = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.2, 10.25, 10.0, 10.1), (77, 10.1, 10.2, 10.0, 10.1)])
    assert intraday.opening_range_breakout(flat, 5) is None
    late = _bars([(0, 10.0, 10.3, 9.9, 10.2), (20, 10.2, 10.5, 10.2, 10.4), (77, 10.4, 10.5, 10.3, 10.4)])
    assert intraday.opening_range_breakout(late, 5) is not None
    assert intraday.opening_range_breakout(late, 5, last_entry_slot=17) is None


def test_stops_are_taken_the_way_that_is_worse_for_us():
    # The breakout bar also reaches the stop: counted as stopped.
    both = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.2, 10.4, 9.8, 10.0), (77, 10.0, 10.6, 10.0, 10.5)])
    assert intraday.opening_range_breakout(both, 5)[:2] == (10.3, 9.9)
    # A later bar opens below the stop: filled at that open, not the stop.
    gap = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.2, 10.4, 10.1, 10.3), (2, 9.7, 9.8, 9.6, 9.7), (77, 9.7, 9.8, 9.6, 9.7)])
    assert intraday.opening_range_breakout(gap, 5)[:2] == (10.3, 9.7)
    # A later bar trades down through it: filled at the stop.
    through = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.2, 10.4, 10.1, 10.3), (2, 10.3, 10.3, 9.8, 9.85), (77, 10.5, 10.6, 10.4, 10.5)])
    assert intraday.opening_range_breakout(through, 5)[:2] == (10.3, 9.9)


def test_a_target_takes_profit_and_a_bar_reaching_both_counts_as_stopped():
    rise = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.2, 10.4, 10.1, 10.35), (2, 10.4, 11.2, 10.4, 11.0), (77, 11.0, 11.5, 10.9, 11.4)])
    assert intraday.opening_range_breakout(rise, 5, target_r=2)[:2] == (10.3, pytest.approx(11.1))   # 10.3 + 2 x 0.4
    assert intraday.opening_range_breakout(rise, 5)[:2] == (10.3, 11.4)                                # no target: to the close
    both = _bars([(0, 10.0, 10.3, 9.9, 10.2), (1, 10.2, 10.4, 10.1, 10.35), (2, 10.4, 11.2, 9.8, 10.0), (77, 10.0, 10.1, 9.9, 10.0)])
    assert intraday.opening_range_breakout(both, 5, target_r=2)[:2] == (10.3, 9.9)


def test_the_feed_falls_back_to_iex_when_the_consolidated_feed_is_refused():
    calls = []

    def fetch(client, symbols, start, end, feed):
        calls.append(feed)
        if feed == "sip":
            raise RuntimeError("subscription does not permit querying recent SIP data")
        return pd.DataFrame({"symbol": list(symbols), "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.2, "volume": 100,
                             "timestamp": pd.Timestamp(f"{start.date()} 14:30", tz="UTC")})

    notes = []
    bars = intraday.fetch_days([("2026-12-14", ["AAA", "BBB"]), ("2026-12-15", ["AAA"])], client=object(), fetch=fetch, log=notes.append)
    assert calls == ["sip", "iex", "sip", "iex"] and set(bars["feed"]) == {"iex"} and len(bars) == 3
    assert sum("refused" in n for n in notes) == 1                           # said once, not every day


def test_the_summary_judges_the_same_money_in_every_trade_and_flags_a_few_big_days():
    trades = pd.DataFrame({"for_date": ["2025-01-02", "2025-01-02", "2025-01-03", "2026-01-05"],
                           "gross": [0.01, -0.02, 0.004, -0.001], "size": [1.0, 0.5, 1.0, 1.0]})
    out = intraday.summarize(trades, cost_bps=(0, 5))
    assert out["trades"] == 4 and out["days"] == 3 and out["won"] == 50.0
    assert out["cost_0"]["per_trade_bps"] == pytest.approx(-17.5, abs=0.05)
    assert out["cost_0"]["median_bps"] == pytest.approx(15.0, abs=0.05)                # between -10 and +40
    assert out["cost_0"]["per_day_bps"] == pytest.approx((-0.005 + 0.004 - 0.001) / 3 * 1e4, abs=0.05)   # each day's trades averaged
    totals = np.array([-0.01, 0.004, -0.001])                                    # each day's trades summed
    assert out["cost_0"]["t"] == pytest.approx(totals.mean() / totals.std(ddof=1) * np.sqrt(3), abs=0.01)
    assert out["cost_0"]["best10_share"] is None                                 # it lost money overall
    assert out["cost_5"]["per_trade_bps"] == pytest.approx(-27.5, abs=0.05)    # 5 each way
    assert out["cost_0"]["years"] == {2025: pytest.approx(-20.0, abs=0.05), 2026: -10.0} and out["cost_0"]["losing_years"] == 2
    winners = pd.DataFrame({"for_date": [f"2025-01-{d:02d}" for d in range(2, 14)], "gross": [0.05] + [0.0] * 10 + [-0.01], "size": 1.0})
    assert intraday.summarize(winners, cost_bps=(0,))["cost_0"]["best10_share"] == pytest.approx(1.25)   # the worst two days gave back a quarter
    assert intraday.summarize(trades.head(0)) == {"trades": 0}
