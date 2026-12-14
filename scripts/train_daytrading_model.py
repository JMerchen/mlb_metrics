"""Fits the day-trading page's range forecast and tests it on years it
was not fitted on (src/mlb_metrics/daytrading.py has the method).

The test is walk-forward: each year from --first-test-year on is
forecast by a model fitted only on the years before it, the 50 stocks
with the best chance of a big range are picked each day as the page
would pick them, and what they then did is counted. Writes

  data/models/daytrading_range_model.json   the model, fitted on everything
  docs/data/daytrading_backtest.json        the test, for the page

Needs years of prices and report dates (scripts/fetch_stock_history.py);
the "Day trading model refit" job downloads them and runs this.

Usage:
  python scripts/train_daytrading_model.py [--raw-dir data/raw/stocks] [--first-test-year 2019]
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, daytrading, stock_data  # noqa: E402

CHANCE_BANDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
RANK_GROUPS = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 200)]


def walk_forward(table, first_test_year):
    """Every row from `first_test_year` on, forecast by a model fitted on
    the years before its own."""
    table = table.dropna(subset=daytrading.FEATURES + ["next_lr"]).copy()
    table["year"] = pd.to_datetime(table["for_date"]).dt.year
    parts = []
    for year in sorted(y for y in table["year"].unique() if y >= first_test_year):
        model = daytrading.fit(table[table["year"] < year])
        parts.append(daytrading.forecast(table[table["year"] == year], model))
    out = pd.concat(parts)
    out["big"] = (out["next_range"] >= config.DAYTRADING_BIG_RANGE).astype(float)
    liquid = out["dollar_volume_22"] >= config.DAYTRADING_MIN_DOLLAR_VOLUME
    out["rank"] = out[liquid].groupby("for_date")["confidence"].rank(ascending=False, method="first")
    return out


def _pct(value, digits=1):
    return round(float(value) * 100, digits)


def summary(scored):
    """What the replay showed, in the shape the page reads."""
    size = config.DAYTRADING_LIST_SIZE
    listed = scored[scored["rank"] <= size]
    miss = np.log(scored["next_lr"]) - scored["central"]
    month = np.log(scored["next_lr"]) - scored["llr22"]
    month_rank = scored.groupby("for_date")["llr22"].rank(ascending=False, method="first")
    best_rank = scored.groupby("for_date")["next_range"].rank(ascending=False, method="first")
    in_band = (scored["next_range"] >= scored["range_low"]) & (scored["next_range"] <= scored["range_high"])
    bands = []
    for low, high in zip(CHANCE_BANDS[:-1], CHANCE_BANDS[1:]):
        rows = scored[(scored["confidence"] >= low) & (scored["confidence"] < high)]
        if len(rows):
            bands.append({"from": int(round(low * 100)), "to": int(round(min(high, 1.0) * 100)), "n": int(len(rows)),
                          "said": _pct(rows["confidence"].mean()), "happened": _pct(rows["big"].mean())})
    ranks = []
    for low, high in RANK_GROUPS:
        rows = scored[(scored["rank"] >= low) & (scored["rank"] <= high)]
        ranks.append({"from": low, "to": high, "said": _pct(rows["confidence"].mean()), "happened": _pct(rows["big"].mean()),
                      "range": _pct(rows["next_range"].mean(), 2)})
    years = []
    for year, rows in listed.groupby("year"):
        everyone = scored[scored["year"] == year]
        years.append({"year": int(year), "said": _pct(rows["confidence"].mean()), "happened": _pct(rows["big"].mean()),
                      "range": _pct(rows["next_range"].mean(), 2), "typical_range": _pct(everyone["next_range"].mean(), 2)})
    return {
        "first_year": int(scored["year"].min()),
        "last_year": int(scored["year"].max()),
        "through": str(pd.to_datetime(scored["for_date"]).max().date()),
        "days": int(scored["for_date"].nunique()),
        "stock_days": int(len(scored)),
        "big_range_pct": config.DAYTRADING_BIG_RANGE * 100,
        "list_size": size,
        "base_rate": _pct(scored["big"].mean()),
        "list": {"said": _pct(listed["confidence"].mean()), "happened": _pct(listed["big"].mean()), "range": _pct(listed["next_range"].mean(), 2),
                 "typical_range": _pct(scored["next_range"].mean(), 2),
                 "best_possible_range": _pct(scored.loc[best_rank <= size, "next_range"].mean(), 2),
                 "last_month_list_range": _pct(scored.loc[month_rank <= size, "next_range"].mean(), 2),
                 "report_day_share": _pct(listed["e0"].mean()),
                 "repeats_from_yesterday": round(float(_repeats(listed)), 1)},
        "miss": {"model": round(float(miss.abs().mean()), 4), "last_month_average": round(float(month.abs().mean()), 4),
                 "yesterday": round(float((np.log(scored["next_lr"]) - scored["llr1"]).abs().mean()), 4)},
        "in_band": _pct(in_band.mean()),
        "report_days": {"n": int((scored["e0"] == 1).sum()), "said": _pct(scored.loc[scored["e0"] == 1, "confidence"].mean()),
                        "happened": _pct(scored.loc[scored["e0"] == 1, "big"].mean())},
        "bands": bands,
        "ranks": ranks,
        "years": years,
    }


def _repeats(listed):
    by_day = listed.groupby("for_date")["symbol"].apply(set)
    sets = list(by_day)
    return np.mean([len(a & b) for a, b in zip(sets[1:], sets[:-1])]) if len(sets) > 1 else 0.0


def guide_shares(scored):
    """From the open, how far a stock went on its smaller side (three
    days in four it stayed within stop_share of the expected range) and
    on its larger side (half of days it reached target_share of it)."""
    up = scored["next_high"] / scored["next_open"] - 1.0
    down = 1.0 - scored["next_low"] / scored["next_open"]
    small = np.minimum(up, down) / scored["expected_range"]
    large = np.maximum(up, down) / scored["expected_range"]
    return float(small.quantile(0.75)), float(large.quantile(0.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.STOCK_RAW_DATA_DIR)
    parser.add_argument("--first-test-year", type=int, default=2019)
    parser.add_argument("--model-path", default=config.DAYTRADING_MODEL_PATH)
    parser.add_argument("--data-dir", default="docs/data")
    args = parser.parse_args()
    prices = stock_data.load(os.path.join(args.raw_dir, "history.parquet"))
    reports_path = os.path.join(args.raw_dir, "earnings_history.csv")
    reports = pd.read_csv(reports_path) if os.path.exists(reports_path) else None
    if reports is None:
        raise SystemExit(f"{reports_path} is missing - the model needs the dates of past quarterly reports.")
    table = daytrading.features(prices, reports)
    scored = walk_forward(table, args.first_test_year)
    report = summary(scored)
    stop_share, target_share = guide_shares(scored)
    report["guides"] = {"stop_share": round(stop_share, 3), "target_share": round(target_share, 3)}

    model = daytrading.fit(table)
    model.update({"trained_through": str(prices["date"].max().date()), "first_day": str(prices["date"].min().date()),
                  "stocks": int(prices["symbol"].nunique()), "big_range": config.DAYTRADING_BIG_RANGE,
                  "stop_share": round(stop_share, 3), "target_share": round(target_share, 3)})
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    with open(args.model_path, "w") as f:
        json.dump(model, f, indent=1)
    with open(os.path.join(args.data_dir, "daytrading_backtest.json"), "w") as f:
        json.dump(report, f, separators=(",", ":"))

    print(f"{report['stock_days']:,} stock-days, {report['first_year']}-{report['last_year']}, each forecast from earlier years only.")
    print(f"Miss on the log of the range: model {report['miss']['model']}, last month's average {report['miss']['last_month_average']}, yesterday {report['miss']['yesterday']}.")
    lst = report["list"]
    print(f"The daily {report['list_size']}: said {lst['said']}% -> a {report['big_range_pct']:.0f}%+ range came {lst['happened']}% (any stock: {report['base_rate']}%).")
    print(f"  moved {lst['range']}% on average; a typical stock {lst['typical_range']}%, last month's 50 widest {lst['last_month_list_range']}%, the best 50 possible {lst['best_possible_range']}%.")
    print(f"  {lst['report_day_share']}% were report days; {lst['repeats_from_yesterday']} of {report['list_size']} were on the day before's list.")
    print(f"The band said to hold 80% held {report['in_band']}%. Report days: said {report['report_days']['said']}% -> {report['report_days']['happened']}%.")
    print("Said -> happened:", ", ".join(f"{b['said']:.0f}->{b['happened']:.0f}" for b in report["bands"]))
    print("By rank:", ", ".join(f"{r['from']}-{r['to']}: {r['happened']}%" for r in report["ranks"]))
    print(f"From the open: the smaller side stayed within {stop_share:.2f} of the expected range 3 days in 4; the larger reached {target_share:.2f} of it half the time.")
    print(f"Model fitted on {model['rows']:,} stock-days through {model['trained_through']} -> {args.model_path}")


if __name__ == "__main__":
    main()
