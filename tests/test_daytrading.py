"""Tests for src/mlb_metrics/daytrading.py: the trading calendar, what is
known at each close, the range forecast and the published list.
(scripts/train_daytrading_model.py holds the test against real prices.)"""

import datetime as dt
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from mlb_metrics import config, daytrading, stock_data

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _prices(symbols=12, days=330, end="2026-12-11", seed=3, thin=(), step=0.004):
    """Made-up stocks, each with its own usual range (stock 0 the calmest),
    on real trading days ending at `end`."""
    rng = np.random.default_rng(seed)
    sessions = [pd.Timestamp(end)]
    while len(sessions) < days:
        day = sessions[-1] - pd.Timedelta(days=1)
        while not daytrading.is_session(day):
            day -= pd.Timedelta(days=1)
        sessions.append(day)
    sessions = sessions[::-1]
    rows = []
    for k in range(symbols):
        symbol = f"S{k:02d}"
        usual = 0.012 + step * k
        close = 50.0 + 10 * k
        for day in sessions:
            spread = usual * np.exp(rng.normal(0, 0.3))
            open_ = close * (1 + rng.normal(0, usual / 3))
            low = open_ * (1 - spread * rng.uniform(0.2, 0.8))
            high = low * (1 + spread)
            close = rng.uniform(low, high)
            rows.append({"date": day, "symbol": symbol, "open": open_, "high": high, "low": low, "close": close,
                         "volume": (2e4 if symbol in thin else 3e6) * np.exp(rng.normal(0, 0.2))})
    return pd.DataFrame(rows)


def _model(**coef):
    grid = list(np.linspace(-0.5, 0.5, len(daytrading.RESIDUAL_PROBS)))
    return {"intercept": 0.0, "coef": {name: coef.get(name, 0.0) for name in daytrading.FEATURES}, "residual_probs": daytrading.RESIDUAL_PROBS,
            "residual_quantiles": grid, "residual_quantiles_report_day": [2 * v for v in grid], "stop_share": 0.33, "target_share": 0.74}


# ---- the calendar ----

def test_the_market_is_shut_on_weekends_and_its_holidays():
    shut = daytrading.market_holidays(2026)
    assert dt.date(2026, 4, 3) in shut                                        # Good Friday
    assert dt.date(2026, 7, 3) in shut                                        # July 4 is a Saturday: the Friday before
    assert dt.date(2026, 6, 19) in shut and dt.date(2021, 6, 18) not in daytrading.market_holidays(2021)   # Juneteenth, from 2022
    assert dt.date(2026, 11, 26) in shut and dt.date(2026, 12, 25) in shut
    assert dt.date(2027, 12, 24) in daytrading.market_holidays(2027)          # Christmas on a Saturday
    assert dt.date(2027, 12, 31) not in daytrading.market_holidays(2027) | daytrading.market_holidays(2028)   # New Year's on one is not made up
    assert not daytrading.is_session("2026-12-12") and daytrading.is_session("2026-12-14")


def test_the_next_session_skips_weekends_and_holidays():
    assert daytrading.sessions_after("2026-12-11", 2) == [pd.Timestamp("2026-12-14"), pd.Timestamp("2026-12-15")]
    assert daytrading.sessions_after("2026-12-24", 1) == [pd.Timestamp("2026-12-28")]     # Christmas, then the weekend
    assert daytrading.sessions_after("2026-04-02", 1) == [pd.Timestamp("2026-04-06")]     # Good Friday


# ---- reports ----

def test_a_report_moves_the_same_day_before_the_close_and_the_next_day_after_it():
    sessions = pd.DatetimeIndex(["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"])
    reports = pd.DataFrame({"symbol": ["A", "B", "C", "D", "E"],
                            "reported_at": ["2026-12-10 07:00", "2026-12-10 16:05", "2026-12-11 16:00", "2026-12-12 09:00", "2027-01-20 16:00"]})
    days = daytrading.reaction_days(reports, sessions)
    assert days == {("A", 0), ("B", 1), ("C", 2), ("D", 2)}                   # C and D over the weekend; E is past the calendar's end
    assert daytrading.reaction_days(None, sessions) == set()


# ---- what is known at each close ----

def test_each_close_carries_its_own_range_the_markets_and_the_day_it_forecasts():
    prices = _prices(symbols=5, days=140)
    table = daytrading.features(prices)
    one = table[table["symbol"] == "S02"].reset_index(drop=True)
    raw = prices[prices["symbol"] == "S02"].reset_index(drop=True)
    log_range = np.log(raw["high"] / raw["low"])
    assert one["llr1"].iloc[-1] == pytest.approx(np.log(log_range.iloc[-1]))
    assert one["llr5"].iloc[-1] == pytest.approx(np.log(log_range.iloc[-5:].mean()))
    assert one["llr22"].iloc[-1] == pytest.approx(np.log(log_range.iloc[-22:].mean()))
    assert np.isnan(one["llr252"].iloc[100]) and not np.isnan(one["llr252"].iloc[130])    # needs half a year
    last_day = prices[prices["date"] == prices["date"].max()]
    assert one["lmkt1"].iloc[-1] == pytest.approx(np.log(np.log(last_day["high"] / last_day["low"]).median()))
    change = raw["close"].iloc[-1] / raw["close"].iloc[-2] - 1
    assert one["neg1"].iloc[-1] == pytest.approx(min(change, 0.0)) and one["abs1"].iloc[-1] == pytest.approx(abs(change))
    # The day forecast and, once played, what it did.
    assert one["for_date"].iloc[-1] == pd.Timestamp("2026-12-14") and np.isnan(one["next_range"].iloc[-1])
    assert one["for_date"].iloc[-2] == raw["date"].iloc[-1]
    assert one["next_range"].iloc[-2] == pytest.approx(raw["high"].iloc[-1] / raw["low"].iloc[-1] - 1)
    assert one["next_open"].iloc[-2] == pytest.approx(raw["open"].iloc[-1])


def test_report_flags_are_about_the_day_being_forecast():
    prices = _prices(symbols=3, days=140)
    reports = pd.DataFrame({"symbol": ["S00", "S01", "S02"], "reported_at": ["2026-12-11 16:30", "2026-12-15 07:00", "2026-12-11 08:00"]})
    last = daytrading.features(prices, reports).groupby("symbol").tail(1).set_index("symbol")
    assert list(last.loc["S00", ["e0", "em1", "ep1"]]) == [1.0, 0.0, 0.0]     # out Friday night: Monday takes it in
    assert list(last.loc["S01", ["e0", "em1", "ep1"]]) == [0.0, 1.0, 0.0]     # out Tuesday morning: Monday is the day before
    assert list(last.loc["S02", ["e0", "em1", "ep1"]]) == [0.0, 0.0, 1.0]     # out Friday morning: Monday is the day after


# ---- the model ----

def test_the_fit_recovers_the_weights_that_made_the_data():
    rng = np.random.default_rng(1)
    n = 6000
    table = pd.DataFrame({name: rng.normal(0, 1, n) for name in daytrading.FEATURES})
    table["e0"] = (rng.uniform(size=n) < 0.2).astype(float)
    noise = rng.normal(0, 0.3, n) * np.where(table["e0"] == 1, 2.0, 1.0)
    table["next_lr"] = np.exp(-4.0 + 0.5 * table["llr22"] + 0.8 * table["e0"] + noise)
    model = daytrading.fit(table)
    assert model["rows"] == n and model["intercept"] == pytest.approx(-4.0, abs=0.03)
    assert model["coef"]["llr22"] == pytest.approx(0.5, abs=0.02) and model["coef"]["e0"] == pytest.approx(0.8, abs=0.05)
    assert model["coef"]["llr5"] == pytest.approx(0.0, abs=0.03)
    spread = lambda grid: grid[-20] - grid[19]                                # noqa: E731 - 10th to 90th percentile
    assert spread(model["residual_quantiles_report_day"]) > 1.7 * spread(model["residual_quantiles"])   # report days miss by more
    assert daytrading.predict(table.head(3), model) == pytest.approx(
        model["intercept"] + sum(model["coef"][name] * table[name].head(3) for name in daytrading.FEATURES))


def test_the_chance_of_a_big_range_is_the_share_of_past_misses_that_would_carry_it_there():
    model = _model()
    need = np.log(np.log(1 + config.DAYTRADING_BIG_RANGE))
    # Forecast exactly at the line: half of past misses are above zero.
    assert daytrading.chance_of([need], model, [False])[0] == pytest.approx(0.5, abs=0.01)
    # 0.25 short of it: the misses run evenly from -0.5 to 0.5, so a quarter are big enough.
    assert daytrading.chance_of([need - 0.25], model, [False])[0] == pytest.approx(0.25, abs=0.01)
    # A report day's misses are twice as wide: three eighths of them are.
    assert daytrading.chance_of([need - 0.25], model, [True])[0] == pytest.approx(0.375, abs=0.01)
    assert daytrading.chance_of([need + 5, need - 5], model, [False, False]).tolist() == [0.997, 0.003]
    low, mid, high = (daytrading.range_at([need], model, [False], prob)[0] for prob in (0.1, 0.5, 0.9))
    assert low < mid < high and mid == pytest.approx(config.DAYTRADING_BIG_RANGE, rel=0.01)
    assert daytrading.range_at([need], model, [True], 0.9)[0] > high


def test_the_list_is_the_likeliest_movers_best_first_without_the_thinly_traded():
    prices = _prices(symbols=12, days=200, thin=("S11",))
    universe = pd.DataFrame({"symbol": [f"S{k:02d}" for k in range(12)], "name": [f"Stock {k}" for k in range(12)], "sector": "Tech"})
    model = _model(llr22=1.0)
    listed = daytrading.todays_list(daytrading.forecast(daytrading.features(prices), model), universe, model, count=5, in_play_count=0)
    assert len(listed) == 5 and list(listed["rank"]) == [1, 2, 3, 4, 5] and set(listed["list"]) == {"movers"}
    assert "S11" not in set(listed["symbol"])                                 # the widest range, but too thin to trade
    assert set(listed["symbol"]) <= {"S06", "S07", "S08", "S09", "S10"}       # the next widest
    assert listed["confidence"].is_monotonic_decreasing
    assert (listed["for_date"] == pd.Timestamp("2026-12-14")).all()
    first = listed.iloc[0]
    assert first["stop_guide"] == pytest.approx(0.33 * first["expected_range"]) and first["target_guide"] == pytest.approx(0.74 * first["expected_range"])
    # Equal money at risk: weight times expected range is the same for all.
    assert np.allclose(listed["size_weight"] * listed["expected_range"], listed["expected_range"].mean())
    assert (listed["range_low"] < listed["expected_range"]).all() and (listed["expected_range"] < listed["range_high"]).all()


def _forecasts(rows):
    """Forecast rows for the last day: (symbol, chance, expected range, last month's average day)."""
    out = []
    for symbol, chance, expected, month in rows:
        out.append({"date": pd.Timestamp("2026-12-14"), "for_date": pd.Timestamp("2026-12-15"), "symbol": symbol, "dollar_volume_22": 5e8,
                    "confidence": chance, "expected_range": expected, "range_low": expected * 0.6, "range_high": expected * 1.7,
                    "usual_range": month, "llr22": np.log(np.log(1 + month)), "e0": 0.0, "close": 100.0})
    return pd.DataFrame(out)


def test_the_in_play_list_is_the_stocks_furthest_beyond_their_own_last_month():
    forecasts = _forecasts([
        ("WILD", 0.99, 0.080, 0.080),    # always wild: tops the movers, nothing unusual
        ("BUSY", 0.95, 0.060, 0.050),    # a mover, a little above its month
        ("WAKE", 0.70, 0.040, 0.016),    # quiet last month, expected 2.5 times that: in play
        ("STIR", 0.60, 0.035, 0.020),    # 1.75 times: in play
        ("CALM", 0.10, 0.020, 0.008),    # 2.5 times its month, but under 3%: not in play
        ("FLAT", 0.50, 0.032, 0.032),
    ])
    universe = pd.DataFrame({"symbol": forecasts["symbol"], "name": forecasts["symbol"].str.title(), "sector": "Tech"})
    listed = daytrading.todays_list(forecasts, universe, _model(), count=2, in_play_count=3)
    assert list(listed["symbol"]) == ["WILD", "BUSY", "WAKE", "STIR"]        # movers first, then in play not among them
    assert list(listed["rank"].astype("float").fillna(0)) == [1, 2, 0, 0]
    assert list(listed["in_play_rank"].astype("float").fillna(0)) == [0, 3, 1, 2]
    assert list(listed["list"]) == ["movers", "both", "in_play", "in_play"]
    # Position size is against the average mover, for every row.
    assert listed["size_weight"].iloc[2] == pytest.approx(0.07 / 0.04)
    feed = daytrading.csv_table(listed, "2026-12-15T06:20:00-0500")
    assert list(feed.columns[-3:]) == ["list", "in_play_rank", "range_vs_last_month"]       # added at the end
    assert feed["range_vs_last_month"].tolist() == pytest.approx([1.0, 1.2, 2.5, 1.75], abs=0.01)
    text = feed.to_csv(index=False).splitlines()
    assert text[3].split(",")[1] == "" and text[3].split(",")[-3:-1] == ["in_play", "1"]   # no movers rank; in-play rank 1


def test_the_feed_has_one_row_a_stock_in_percent_with_its_day():
    prices = _prices(symbols=8, days=200)
    universe = pd.DataFrame({"symbol": [f"S{k:02d}" for k in range(8)], "name": "Stock", "sector": "Tech"})
    reports = pd.DataFrame({"symbol": ["S07"], "reported_at": ["2026-12-11 16:30"]})
    model = _model(llr22=1.0, e0=0.8)
    listed = daytrading.todays_list(daytrading.forecast(daytrading.features(prices, reports), model), universe, model, count=4, in_play_count=0)
    feed = daytrading.csv_table(listed, "2026-12-14T06:20:00-0500")
    assert list(feed.columns) == daytrading.CSV_COLUMNS
    assert set(feed["for_date"]) == {"2026-12-14"} and set(feed["lean"]) == {"none"} and set(feed["generated_at"]) == {"2026-12-14T06:20:00-0500"}
    top = feed.iloc[0]
    assert top["symbol"] == "S07" and top["earnings_day"] == "yes"            # the report lifts it to the top
    assert 0 < top["confidence"] <= 99.7 and top["range_low_pct"] < top["expected_range_pct"] < top["range_high_pct"]
    assert top["expected_range_pct"] == pytest.approx(listed["expected_range"].iloc[0] * 100, abs=0.006)
    assert top["avg_dollar_volume_m"] > 100


def test_the_record_keeps_the_two_lists_apart():
    log = pd.DataFrame({"for_date": "2026-12-15", "rank": [1, 2, np.nan], "symbol": ["A", "B", "C"], "confidence": [90.0, 70.0, 60.0],
                        "expected_range_pct": 5.0, "range_low_pct": 3.0, "range_high_pct": 8.0, "earnings_day": "no",
                        "actual_range_pct": [6.0, 2.0, 4.0], "big_range": [1.0, 0.0, 1.0], "list": ["movers", "both", "in_play"], "in_play_rank": [np.nan, 2, 1]})
    done = daytrading.record(log)
    assert done["picks"] == 2 and done["said"] == 80.0 and done["happened"] == 50.0          # A and B
    assert done["in_play"]["picks"] == 2 and done["in_play"]["said"] == 65.0 and done["in_play"]["happened"] == 50.0   # B and C
    old = log.drop(columns=["list", "in_play_rank"])                          # lists logged before the in-play list count as movers
    assert daytrading.record(old)["picks"] == 3


def test_a_list_is_logged_and_graded_when_its_day_has_been_played():
    listed = pd.DataFrame({"for_date": "2026-12-14", "rank": [1, 2], "symbol": ["AAA", "BBB"], "confidence": [80.0, 50.0],
                           "expected_range_pct": [5.0, 3.0], "range_low_pct": [3.0, 2.0], "range_high_pct": [8.0, 5.0], "earnings_day": ["no", "no"]})
    before = pd.DataFrame({"date": pd.to_datetime(["2026-12-11", "2026-12-11"]), "symbol": ["AAA", "BBB"], "open": 10.0, "high": 10.5, "low": 10.0, "close": 10.2, "volume": 1e6})
    log = daytrading.update_log(None, listed, before)
    assert len(log) == 2 and log["actual_range_pct"].isna().all()
    assert daytrading.record(log) == {"picks": 0, "days": 0}
    # Built again before the day is played: the later list is the one on record.
    log = daytrading.update_log(log, listed.assign(confidence=[90.0, 60.0]), before)
    assert len(log) == 2 and list(log["confidence"]) == [90.0, 60.0]
    played = pd.concat([before, pd.DataFrame({"date": pd.to_datetime(["2026-12-14", "2026-12-14"]), "symbol": ["AAA", "BBB"], "open": 10.0,
                                              "high": [10.6, 10.1], "low": 10.0, "close": 10.0, "volume": 1e6})])
    log = daytrading.update_log(log, listed.assign(for_date="2026-12-15"), played)
    assert len(log) == 4
    graded = log[log["for_date"] == "2026-12-14"]
    assert list(graded["actual_range_pct"]) == [6.0, 1.0] and list(graded["big_range"]) == [1.0, 0.0]
    done = daytrading.record(log)
    assert done["picks"] == 2 and done["days"] == 1 and done["said"] == 75.0 and done["happened"] == 50.0
    assert done["in_band"] == 50.0 and done["actual_range"] == 3.5            # AAA landed in its band, BBB under its
    # Once graded, a day's list is never rewritten.
    again = daytrading.update_log(log, listed.assign(confidence=[1.0, 1.0]), played)
    assert list(again[again["for_date"] == "2026-12-14"]["confidence"]) == [90.0, 60.0] and len(again) == 4


# ---- report dates on file ----

def test_report_dates_are_looked_up_again_weekly_and_daily_as_a_report_nears():
    cache = pd.DataFrame({"symbol": ["FAR", "NEAR", "OLD", "PAST", "TODAY"],
                          "reported_at": ["2027-02-01 16:00", "2026-12-17 16:00", "2027-02-01 16:00", "2026-11-01 16:00", "2026-12-16 16:00"],
                          "checked_on": ["2026-12-12", "2026-12-12", "2026-12-05", "2026-12-12", "2026-12-14"]})
    due = stock_data.reports_due(cache, ["FAR", "NEAR", "OLD", "PAST", "TODAY", "NEW"], "2026-12-14")
    assert due == ["NEAR", "OLD", "PAST", "NEW"]                              # FAR can wait; TODAY was already looked up

    def fetch(symbol, limit):
        if symbol == "OLD":
            return None                                                       # Yahoo gave nothing: keep what was there
        return pd.DataFrame({"x": [1]}, index=pd.DatetimeIndex(["2026-12-18 16:00"]).tz_localize("America/New_York"))

    fresh = stock_data.refresh_reports(cache, ["FAR", "NEAR", "OLD", "PAST", "TODAY", "NEW"], "2026-12-14", fetch=fetch, log=lambda text: None)
    by = fresh.set_index("symbol")
    assert by.loc["NEAR", "reported_at"] == "2026-12-18 16:00" and by.loc["NEAR", "checked_on"] == "2026-12-14"
    assert by.loc["OLD", "checked_on"] == "2026-12-05" and by.loc["NEW", "reported_at"] == "2026-12-18 16:00"
    assert by.loc["FAR", "checked_on"] == "2026-12-12"


# ---- the daily script, end to end ----

def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_daily_build_writes_the_feed_the_page_data_and_the_log(tmp_path, monkeypatch):
    prices = _prices(symbols=60, days=330, step=0.0004)
    universe = pd.DataFrame({"symbol": sorted(prices["symbol"].unique()), "name": "Stock", "sector": "Tech"})
    raw = tmp_path / "raw"
    raw.mkdir()
    stock_data.save(prices, raw / "history.parquet")
    with open(tmp_path / "model.json", "w") as f:
        json.dump(dict(_model(llr22=1.0), trained_through="2026-12-11"), f)
    build = _script("build_daytrading")
    monkeypatch.setattr(build, "read_universe", lambda raw_dir: universe)
    args = ["build", "--raw-dir", str(raw), "--data-dir", str(tmp_path), "--feed-dir", str(tmp_path / "feed"), "--model-path", str(tmp_path / "model.json"),
            "--log-path", str(tmp_path / "log" / "log.csv"), "--prices", str(raw / "history.parquet"), "--no-report-lookup"]
    monkeypatch.setattr("sys.argv", args + ["--now", "2026-12-14 06:20"])
    build.main()
    feed = pd.read_csv(tmp_path / "feed" / "todaysstocks.csv")
    assert len(feed) == config.DAYTRADING_LIST_SIZE and set(feed["for_date"]) == {"2026-12-14"}
    assert (tmp_path / "feed" / "todaysstocks").read_text() == (tmp_path / "feed" / "todaysstocks.csv").read_text()
    page = json.loads((tmp_path / "daytrading.json").read_text())
    assert page["for_date"] == "2026-12-14" and page["prices_through"] == "2026-12-11" and len(page["stocks"]) == config.DAYTRADING_LIST_SIZE
    assert len(page["stocks"][0]["history"]) == 90 and page["stocks"][0]["history"][-1][0] == "2026-12-11"
    assert page["record"] == {"picks": 0, "days": 0} and len(page["market"]) > 100
    assert len(pd.read_csv(tmp_path / "log" / "log.csv")) == config.DAYTRADING_LIST_SIZE
    # A scheduled run starting late, mid-session on the 14th, leaves the list published before the open alone.
    feed_file = tmp_path / "feed" / "todaysstocks.csv"
    before = feed_file.read_text()
    extra = prices[prices["date"] == prices["date"].max()].assign(date=pd.Timestamp("2026-12-14"))
    stock_data.save(pd.concat([prices, extra]), raw / "history.parquet")
    monkeypatch.setattr("sys.argv", args + ["--now", "2026-12-14 11:00"])
    build.main()
    assert feed_file.read_text() == before
    # With no list yet for the day it still builds one, setting aside the half-made bar in hand.
    feed_file.unlink()
    build.main()
    assert set(pd.read_csv(feed_file)["for_date"]) == {"2026-12-14"}
    # Before the open, a later run may still replace the morning's list.
    monkeypatch.setattr("sys.argv", args + ["--now", "2026-12-14 09:10"])
    build.main()
    assert pd.read_csv(feed_file)["generated_at"].iloc[0].startswith("2026-12-14T09:10")
    # Started after the close but before the day's final prices are in: nothing is written.
    monkeypatch.setattr("sys.argv", args + ["--now", "2026-12-14 17:10"])
    with pytest.raises(SystemExit, match="session is over"):
        build.main()
    # After 6 PM the day's bar is used and the list is for the next session.
    monkeypatch.setattr("sys.argv", args + ["--now", "2026-12-14 18:05"])
    build.main()
    assert set(pd.read_csv(tmp_path / "feed" / "todaysstocks.csv")["for_date"]) == {"2026-12-15"}
    # Stale prices: nothing is published for a day already gone.
    monkeypatch.setattr("sys.argv", args + ["--now", "2026-12-17 06:20"])
    with pytest.raises(SystemExit, match="past"):
        build.main()
