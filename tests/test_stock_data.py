"""Tests for src/mlb_metrics/stock_data.py: the watched stocks and their
daily prices."""

import io

import numpy as np
import pandas as pd

from mlb_metrics import stock_data


def _wide(prices):
    """Yahoo's shape: a column for each (stock, price), a row for each day."""
    frames = {}
    for symbol, rows in prices.items():
        frames[symbol] = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]).set_index("Date")
    wide = pd.concat(frames, axis=1)
    wide.index = pd.to_datetime(wide.index)
    return wide


def test_the_watch_list_is_symbol_name_and_sector():
    text = "Symbol,Security,GICS Sector,GICS Sub-Industry\nMMM,3M,Industrials,x\nBRK.B,Berkshire Hathaway,Financials,y\nMMM,3M,Industrials,x\n"
    table = stock_data.read_universe(io.StringIO(text))
    assert list(table.columns) == ["symbol", "name", "sector"]
    assert list(table["symbol"]) == ["BRK.B", "MMM"]                          # once each, in order
    assert stock_data.yahoo_symbol("BRK.B") == "BRK-B"


def test_a_wide_table_becomes_one_row_per_stock_per_day():
    wide = _wide({
        "AAA": [("2026-01-05", 10.0, 11.0, 9.5, 10.5, 1000), ("2026-01-06", 10.5, 10.8, 10.1, 10.2, 1200)],
        "BRK-B": [("2026-01-05", 400.0, 404.0, 398.0, 401.0, 50), ("2026-01-06", np.nan, np.nan, np.nan, np.nan, np.nan)],
    })
    table = stock_data.tidy(wide, ["AAA", "BRK.B"])
    assert list(table.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert len(table) == 3                                                    # the day BRK.B did not trade is left out
    assert set(table["symbol"]) == {"AAA", "BRK.B"}                           # our spelling, not Yahoo's
    assert table.loc[table["symbol"] == "AAA", "high"].tolist() == [11.0, 10.8]


def test_days_whose_prices_cannot_be_right_are_left_out():
    wide = _wide({"AAA": [
        ("2026-01-05", 10.0, 11.0, 9.5, 10.5, 1000),
        ("2026-01-06", 10.0, 9.0, 9.5, 9.2, 1000),                            # high under the low
        ("2026-01-07", 10.0, 11.0, 9.5, 12.0, 1000),                          # close above the high
        ("2026-01-08", 10.0, 11.0, 9.5, 10.5, 0),                             # nothing traded
    ]})
    table = stock_data.tidy(wide, ["AAA"])
    assert table["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-01-05"]
    assert stock_data.tidy(None, ["AAA"]).empty


def test_an_open_just_outside_the_days_range_widens_it():
    wide = _wide({"APTV": [("2026-12-11", 36.0, 36.5, 35.8, 36.2, 3_000_000),
                           ("2026-12-14", 37.0, 36.85, 35.47, 35.70, 3_377_566)],          # the opening trade is missing from the high
                  "LOW": [("2026-12-14", 10.0, 10.4, 10.05, 10.3, 1000)]})                  # ...and here from the low
    rejects = []
    table = stock_data.tidy(wide, ["APTV", "LOW"], rejects).set_index(["symbol", "date"])
    day = table.loc[("APTV", pd.Timestamp("2026-12-14"))]
    assert (day["high"], day["low"], day["open"], day["close"]) == (37.0, 35.47, 37.0, 35.70)
    assert table.loc[("LOW", pd.Timestamp("2026-12-14")), "low"] == 10.0
    assert table.loc[("APTV", pd.Timestamp("2026-12-11")), "high"] == 36.5    # a sound day is untouched
    assert rejects == []


def test_a_stocks_latest_day_is_reported_when_it_is_left_out():
    wide = _wide({"AAA": [("2026-12-11", 10.0, 11.0, 9.5, 10.5, 1000), ("2026-12-14", 10.0, 11.0, 9.5, 12.0, 1000)],
                  "AWK": [("2026-12-11", 10.0, 11.0, 9.5, 10.5, 1000), ("2026-12-14", np.nan, np.nan, np.nan, np.nan, np.nan)],
                  "BBB": [("2026-12-11", 10.0, 11.0, 9.5, 10.5, 1000), ("2026-12-14", 10.0, 11.0, 9.5, 10.5, 1000)]})
    rejects = []
    stock_data.tidy(wide, ["AAA", "AWK", "BBB"], rejects)
    assert [(r["symbol"], r["date"], r["close"]) for r in rejects] == [("AAA", "2026-12-14", 12.0), ("AWK", "2026-12-14", None)]


def test_a_stock_that_came_back_empty_is_asked_for_again():
    asked = []

    def fetch(symbols, **window):
        asked.append((list(symbols), window))
        rows = {s: [("2026-01-05", 10.0, 11.0, 9.5, 10.5, 1000)] for s in symbols if not (s == "BBB" and len(asked) == 1)}
        return _wide(rows)

    notes = []
    table = stock_data.download(["AAA", "BBB"], period="1mo", pause=0, fetch=fetch, log=notes.append)
    assert asked == [(["AAA", "BBB"], {"period": "1mo"}), (["BBB"], {"period": "1mo"})]
    assert sorted(table["symbol"]) == ["AAA", "BBB"]
    assert "1 stocks came back empty" in notes[0]


def test_a_failed_batch_does_not_lose_the_others():
    def fetch(symbols, **window):
        if "BBB" in symbols:
            raise RuntimeError("too many requests")
        return _wide({s: [("2026-01-05", 10.0, 11.0, 9.5, 10.5, 1000)] for s in symbols})

    table = stock_data.download(["AAA", "BBB"], start="2026-01-01", batch=1, pause=0, tries=2, fetch=fetch, log=lambda text: None)
    assert list(table["symbol"]) == ["AAA"]


def test_a_saved_history_reads_back_the_same(tmp_path):
    wide = _wide({"AAA": [("2026-01-05", 10.0, 11.0, 9.5, 10.5, 1000), ("2026-01-06", 10.5, 10.75, 10.0, 10.25, 1200)]})
    table = stock_data.tidy(wide, ["AAA"])
    path = tmp_path / "history.parquet"
    stock_data.save(table, path)
    back = stock_data.load(path)
    pd.testing.assert_frame_equal(back, table.astype({"volume": "float64"}), check_dtype=False)
