"""Which stocks are worth a day trader's attention today.

A day trader needs a stock to move between the open and the close. How
far a stock moves inside a day - its high against its low - is one of
the few things about tomorrow's market that can be forecast: quiet days
follow quiet days and wild ones follow wild ones. Which WAY it moves
cannot (scripts/backtest_daytrading_direction.py has the tests), so this
ranks stocks by the chance of a big range and says nothing of direction.

The forecast, for each stock each morning, from prices through the last
close (scripts/train_daytrading_model.py fits it and tests it on years
it was not fitted on):

  the log of the day's range (high / low) is a weighted sum of
    - the stock's own range yesterday, over the last week, the last
      month and the last year,
    - the typical stock's range yesterday, last week and last month,
    - yesterday's move (a fall adds more than a rise),
    - how heavy yesterday's trading was against the month before,
    - whether the day is the one that takes in a quarterly report (the
      range roughly doubles), or the day either side of it.

What the forecast missed by in the past gives the rest: the band the
range should land in, and the chance it reaches config.DAYTRADING_BIG_RANGE
(the "confidence" the list is ranked by)."""

import datetime as dt

import numpy as np
import pandas as pd
from dateutil.easter import easter

from mlb_metrics import config

FEATURES = ["llr1", "llr5", "llr22", "llr252", "lmkt1", "lmkt5", "lmkt22", "neg1", "abs1", "volsurp", "e0", "em1", "ep1"]
# A range under this (one fifth of one percent) is a stale quote, not a
# trading day; it is lifted to this so its log is not absurd.
MIN_LOG_RANGE = 0.002
RESIDUAL_PROBS = [round(0.005 * step, 3) for step in range(1, 200)]


# ---- the trading calendar ----

def _observed(day):
    """A holiday on a Saturday closes the market the Friday before; one
    on a Sunday, the Monday after."""
    if day.weekday() == 5:
        return day - dt.timedelta(days=1)
    if day.weekday() == 6:
        return day + dt.timedelta(days=1)
    return day


def _nth_weekday(year, month, weekday, nth):
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


def market_holidays(year):
    """The weekdays the New York Stock Exchange is shut in `year`."""
    last_may = dt.date(year, 5, 31)
    days = {
        _nth_weekday(year, 1, 0, 3),                                          # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),                                          # Presidents' Day
        easter(year) - dt.timedelta(days=2),                                  # Good Friday
        last_may - dt.timedelta(days=last_may.weekday()),                     # Memorial Day
        _observed(dt.date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),                                          # Labor Day
        _nth_weekday(year, 11, 3, 4),                                         # Thanksgiving
        _observed(dt.date(year, 12, 25)),
    }
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))                             # Juneteenth
    new_year = dt.date(year, 1, 1)
    if new_year.weekday() != 5:                                               # on a Saturday it is not made up
        days.add(_observed(new_year))
    return days


def is_session(day):
    day = pd.Timestamp(day).date()
    return day.weekday() < 5 and day not in market_holidays(day.year)


def sessions_after(day, count=1):
    """The next `count` trading days after `day`."""
    day = pd.Timestamp(day).date()
    out = []
    while len(out) < count:
        day += dt.timedelta(days=1)
        if is_session(day):
            out.append(pd.Timestamp(day))
    return out


# ---- quarterly reports ----

def reaction_days(reports, sessions):
    """The trading day that takes in each quarterly report: the same day
    for one out before the close, the next for one out after it.
    `reports` has symbol and reported_at (New York time); returns the
    set of (symbol, position of that day in `sessions`)."""
    if reports is None or len(reports) == 0:
        return set()
    when = pd.to_datetime(reports["reported_at"])
    first = when.dt.normalize() + pd.to_timedelta((when.dt.hour >= 16).astype(int), unit="D")
    index = pd.DatetimeIndex(sessions)
    at = index.searchsorted(first.values)
    keep = (at < len(index)) & (first >= index[0]).values
    # A report more than a long weekend from the next trading day on file
    # is past the end of the calendar, not due on its last day.
    gap = np.full(len(at), 99.0)
    gap[keep] = (index[at[keep]] - first[keep].values).days
    keep &= gap <= 5
    return set(zip(reports["symbol"][keep], at[keep].tolist()))


# ---- what is known at each close ----

def features(prices, reports=None, ahead=2):
    """One row per stock per day: what is known at that day's close
    (FEATURES), the session it forecasts (`for_date`) and, where that
    session has been played, its range (`next_lr`, `next_range`).

    `prices` is stock_data's table. The calendar is run `ahead` sessions
    past its last day so the latest close can be given tomorrow's
    report flags."""
    table = prices.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    known = sorted(table["date"].unique())
    sessions = pd.DatetimeIndex(list(known) + sessions_after(known[-1], ahead))
    position = pd.Series(np.arange(len(known)), index=pd.DatetimeIndex(known))
    table["at"] = position.reindex(table["date"]).to_numpy()
    by = table.groupby("symbol", sort=False)
    table["lr"] = np.log(table["high"] / table["low"]).clip(lower=MIN_LOG_RANGE)
    table["range"] = table["high"] / table["low"] - 1.0
    table["dollar_volume"] = table["close"] * table["volume"]
    log_dollars = np.log(table["dollar_volume"])
    change = table["close"] / by["close"].shift(1) - 1.0

    def rolling(values, window, least):
        return values.groupby(table["symbol"], sort=False).transform(lambda s: s.rolling(window, min_periods=least).mean())

    table["llr1"] = np.log(table["lr"])
    table["llr5"] = np.log(rolling(table["lr"], 5, 3))
    table["llr22"] = np.log(rolling(table["lr"], 22, 11))
    table["llr252"] = np.log(rolling(table["lr"], 252, 126))
    market = table.groupby("date")["lr"].median()
    for name, window in [("lmkt1", 1), ("lmkt5", 5), ("lmkt22", 22)]:
        table[name] = np.log(market.rolling(window, min_periods=window).mean()).reindex(table["date"]).to_numpy()
    table["neg1"] = change.clip(upper=0.0)
    table["abs1"] = change.abs()
    before = log_dollars.groupby(table["symbol"], sort=False).transform(lambda s: s.shift(1).rolling(22, min_periods=11).mean())
    table["volsurp"] = log_dollars - before
    table["dollar_volume_22"] = rolling(table["dollar_volume"], 22, 11)

    reacting = reaction_days(reports, sessions)
    pairs = list(zip(table["symbol"], table["at"]))
    table["e0"] = np.array([(symbol, at + 1) in reacting for symbol, at in pairs], dtype=float)
    table["em1"] = np.array([(symbol, at + 2) in reacting for symbol, at in pairs], dtype=float)
    table["ep1"] = np.array([(symbol, at) in reacting for symbol, at in pairs], dtype=float)

    table["for_date"] = sessions[table["at"].to_numpy() + 1]
    following = by["date"].shift(-1)
    played = following == table["for_date"]
    table["next_lr"] = by["lr"].shift(-1).where(played)
    table["next_range"] = by["range"].shift(-1).where(played)
    for column in ["open", "high", "low", "close"]:
        table[f"next_{column}"] = by[column].shift(-1).where(played)
    return table


# ---- the model ----

def fit(table):
    """Least squares of the log of the next session's log range on
    FEATURES, and how far the fit missed (the residual's quantiles), for
    ordinary days and for report days apart since those miss by more."""
    rows = table.dropna(subset=FEATURES + ["next_lr"])
    x = np.column_stack([np.ones(len(rows))] + [rows[name].to_numpy(dtype=float) for name in FEATURES])
    y = np.log(rows["next_lr"].to_numpy(dtype=float))
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ weights
    report_day = rows["e0"].to_numpy() == 1.0
    return {
        "rows": int(len(rows)),
        "intercept": float(weights[0]),
        "coef": {name: float(value) for name, value in zip(FEATURES, weights[1:])},
        "residual_probs": RESIDUAL_PROBS,
        "residual_quantiles": [float(v) for v in np.quantile(residual[~report_day], RESIDUAL_PROBS)],
        "residual_quantiles_report_day": [float(v) for v in np.quantile(residual[report_day] if report_day.sum() >= 500 else residual, RESIDUAL_PROBS)],
    }


def predict(table, model):
    """The model's central value (before the residual's median is added)
    of the log of the next session's log range, per row."""
    total = np.full(len(table), model["intercept"])
    for name in FEATURES:
        total = total + model["coef"][name] * table[name].to_numpy(dtype=float)
    return total


def _residual_at(model, report_day, prob):
    grid = np.where(np.asarray(report_day, dtype=bool)[:, None], np.asarray(model["residual_quantiles_report_day"])[None, :],
                    np.asarray(model["residual_quantiles"])[None, :])
    probs = np.asarray(model["residual_probs"])
    return np.array([np.interp(prob, probs, row) for row in grid])


def range_at(central, model, report_day, prob):
    """The range (high over low, less one) the forecast puts `prob` of
    days under."""
    return np.exp(np.exp(np.asarray(central) + _residual_at(model, report_day, prob))) - 1.0


def chance_of(central, model, report_day, big_range=None):
    """The chance the range reaches `big_range`: the share of past misses
    large enough to carry this forecast there."""
    big_range = config.DAYTRADING_BIG_RANGE if big_range is None else big_range
    need = np.log(np.log(1.0 + big_range)) - np.asarray(central, dtype=float)
    probs = np.asarray(model["residual_probs"])
    out = np.empty(len(need))
    for i, (gap, on_report_day) in enumerate(zip(need, np.asarray(report_day, dtype=bool))):
        grid = model["residual_quantiles_report_day"] if on_report_day else model["residual_quantiles"]
        out[i] = 1.0 - np.interp(gap, grid, probs, left=0.0, right=1.0)
    return np.clip(out, 0.003, 0.997)


def forecast(table, model):
    """`table` (features' rows) with the forecast added: the chance of a
    big range, the expected range (the middle of what it could be) and
    the band 8 days in 10 should land in, all as fractions."""
    out = table.dropna(subset=FEATURES).copy()
    central = predict(out, model)
    report_day = out["e0"].to_numpy() == 1.0
    out["central"] = central
    out["confidence"] = chance_of(central, model, report_day)
    out["expected_range"] = range_at(central, model, report_day, 0.5)
    out["range_low"] = range_at(central, model, report_day, 0.1)
    out["range_high"] = range_at(central, model, report_day, 0.9)
    out["usual_range"] = np.exp(np.exp(out["llr252"])) - 1.0
    return out


def last_month_range(table):
    """A stock's average day over the last month, as a range (high over
    low, less one): what a program could work out for itself at wakeup."""
    return np.exp(np.exp(table["llr22"])) - 1.0


def todays_list(forecasts, universe, model, count=None, in_play_count=None):
    """Two lists for the session after the last close, with the guides a
    trading program needs; stocks too thinly traded to get in and out of
    are left off.

    "movers": the `count` stocks likeliest to make a big range, best first
    (`rank`). "in play": the `in_play_count` stocks expected to move
    furthest beyond their own last month, among those expected to make a
    big range (`in_play_rank`). A stock on both is listed once, with
    both ranks; `list` says which ("movers", "in_play" or "both"). Rows
    come movers first, then the in-play stocks not among them."""
    count = config.DAYTRADING_LIST_SIZE if count is None else count
    in_play_count = config.DAYTRADING_IN_PLAY_SIZE if in_play_count is None else in_play_count
    last = forecasts["date"].max()
    rows = forecasts[(forecasts["date"] == last) & (forecasts["dollar_volume_22"] >= config.DAYTRADING_MIN_DOLLAR_VOLUME)].copy()
    rows["vs_month"] = rows["expected_range"] / last_month_range(rows)
    movers = rows.sort_values(["confidence", "expected_range"], ascending=False).head(count)
    movers = pd.Series(np.arange(1, len(movers) + 1), index=movers.index)
    candidates = rows[rows["expected_range"] >= config.DAYTRADING_BIG_RANGE].sort_values(["vs_month", "expected_range"], ascending=False).head(in_play_count)
    in_play = pd.Series(np.arange(1, len(candidates) + 1), index=candidates.index)
    rows = rows.loc[movers.index.union(in_play.index)].copy()
    rows["rank"] = movers.reindex(rows.index).astype("Int64")
    rows["in_play_rank"] = in_play.reindex(rows.index).astype("Int64")
    rows["list"] = np.where(rows["rank"].notna() & rows["in_play_rank"].notna(), "both", np.where(rows["rank"].notna(), "movers", "in_play"))
    rows["_order"] = np.where(rows["rank"].notna(), rows["rank"].astype("float").fillna(0), 1000 + rows["in_play_rank"].astype("float").fillna(0))
    rows = rows.sort_values("_order").drop(columns="_order")
    rows = rows.merge(universe[["symbol", "name", "sector"]], on="symbol", how="left")
    rows["stop_guide"] = rows["expected_range"] * model["stop_share"]
    rows["target_guide"] = rows["expected_range"] * model["target_share"]
    # The same money at risk in each: a stock expected to move twice as
    # far gets half the position (against the average mover).
    rows["size_weight"] = rows.loc[rows["rank"].notna(), "expected_range"].mean() / rows["expected_range"]
    return rows.reset_index(drop=True)


# ---- the published files ----

# New columns go at the end, so a program reading by position still works.
CSV_COLUMNS = ["for_date", "rank", "symbol", "name", "sector", "confidence", "expected_range_pct", "range_low_pct", "range_high_pct",
               "range_vs_usual", "earnings_day", "stop_guide_pct", "target_guide_pct", "size_weight", "avg_dollar_volume_m",
               "last_close", "lean", "generated_at", "list", "in_play_rank", "range_vs_last_month"]


def csv_table(rows, generated_at):
    """The list as the file trading programs read (docs/daytrading/todaysstocks.csv)."""
    out = pd.DataFrame({
        "for_date": pd.to_datetime(rows["for_date"]).dt.strftime("%Y-%m-%d"),
        "rank": rows["rank"],
        "symbol": rows["symbol"],
        "name": rows["name"],
        "sector": rows["sector"],
        "confidence": (rows["confidence"] * 100).round(1),
        "expected_range_pct": (rows["expected_range"] * 100).round(2),
        "range_low_pct": (rows["range_low"] * 100).round(2),
        "range_high_pct": (rows["range_high"] * 100).round(2),
        "range_vs_usual": (rows["expected_range"] / rows["usual_range"]).round(2),
        "earnings_day": np.where(rows["e0"] == 1.0, "yes", "no"),
        "stop_guide_pct": (rows["stop_guide"] * 100).round(2),
        "target_guide_pct": (rows["target_guide"] * 100).round(2),
        "size_weight": rows["size_weight"].round(2),
        "avg_dollar_volume_m": (rows["dollar_volume_22"] / 1e6).round(0).astype(int),
        "last_close": rows["close"].round(2),
        # Nothing known before the open says which way a stock will go by
        # enough to trade on; the column says so rather than leave it out.
        "lean": "none",
        "generated_at": generated_at,
        "list": rows["list"],
        "in_play_rank": rows["in_play_rank"],
        "range_vs_last_month": (rows["expected_range"] / last_month_range(rows)).round(2),
    })
    return out[CSV_COLUMNS]


LOG_COLUMNS = ["for_date", "rank", "symbol", "confidence", "expected_range_pct", "range_low_pct", "range_high_pct", "earnings_day",
               "actual_range_pct", "big_range", "list", "in_play_rank"]


def update_log(log, listed, prices):
    """The running record of every list published and how it turned out.
    Adds `listed` (csv_table's rows) for its day - in place of that day's
    earlier list if it has not been graded yet, since the last one built
    before the open is the one read - and fills in the real range of any
    logged day the prices now cover."""
    log = pd.DataFrame(columns=LOG_COLUMNS) if log is None else log.copy()
    for column in LOG_COLUMNS:
        if column not in log.columns:
            log[column] = np.nan
    log["for_date"] = log["for_date"].astype(str)
    if len(listed):
        day = listed["for_date"].iloc[0]
        same_day = log["for_date"] == day
        if not log.loc[same_day, "actual_range_pct"].notna().any():
            fresh = listed[[c for c in LOG_COLUMNS if c in listed.columns]].copy()
            fresh["actual_range_pct"] = np.nan
            fresh["big_range"] = np.nan
            log = fresh if log[~same_day].empty else pd.concat([log[~same_day], fresh], ignore_index=True)
    actual = prices.assign(for_date=prices["date"].dt.strftime("%Y-%m-%d"), real=(prices["high"] / prices["low"] - 1.0) * 100)
    real = actual.set_index(["for_date", "symbol"])["real"]
    keys = pd.MultiIndex.from_arrays([log["for_date"], log["symbol"]])
    found = real.reindex(keys).to_numpy()
    waiting = log["actual_range_pct"].isna().to_numpy() & ~np.isnan(found)
    log.loc[waiting, "actual_range_pct"] = np.round(found[waiting], 2)
    log.loc[waiting, "big_range"] = (found[waiting] >= config.DAYTRADING_BIG_RANGE * 100).astype(float)
    log = log.reindex(columns=LOG_COLUMNS)
    order = log["rank"].astype("float").fillna(1000 + log["in_play_rank"].astype("float").fillna(0))
    return log.assign(_order=order).sort_values(["for_date", "_order"]).drop(columns="_order").reset_index(drop=True)


def record(log, which="movers"):
    """How the published lists have done: of the graded picks, the
    chance said against how often the big range came, how often the
    range landed in its band, and the same by day for the page.
    `which` is "movers" (rows from before the in-play list count as
    movers) or "in_play"; the in-play record rides along under that key."""
    if log is None or len(log) == 0:
        return {"picks": 0, "days": 0}
    graded = log.dropna(subset=["actual_range_pct"])
    kind = graded["list"] if "list" in graded else pd.Series("movers", index=graded.index)
    kind = kind.fillna("movers")
    if which == "movers":
        out = _record(graded[kind.isin(["movers", "both"])])
        if out["picks"]:
            out["in_play"] = _record(graded[kind.isin(["in_play", "both"])])
        return out
    return _record(graded[kind.isin(["in_play", "both"])])


def _record(graded):
    if graded.empty:
        return {"picks": 0, "days": 0}
    in_band = (graded["actual_range_pct"] >= graded["range_low_pct"]) & (graded["actual_range_pct"] <= graded["range_high_pct"])
    return {
        "picks": int(len(graded)),
        "days": int(graded["for_date"].nunique()),
        "first_day": str(graded["for_date"].min()),
        "last_day": str(graded["for_date"].max()),
        "said": round(float(graded["confidence"].mean()), 1),
        "happened": round(float(graded["big_range"].mean() * 100), 1),
        "expected_range": round(float(graded["expected_range_pct"].mean()), 2),
        "actual_range": round(float(graded["actual_range_pct"].mean()), 2),
        "in_band": round(float(in_band.mean() * 100), 1),
    }
