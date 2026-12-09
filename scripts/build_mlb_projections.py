"""Writes docs/data/mlb_projections.json - next season's projected wins
and playoff chances for every team - for the Projections section of the
MLB Picks page (src/mlb_metrics/mlb_projections.py has the method and the
why; docs/mlb_projections.js draws it).

Safe to run every day: it projects the season after the one in the
schedule file only once that season is complete, and otherwise leaves the
file as it is - so through a season the page keeps that season's
preseason projection.

Usage:
  python scripts/build_mlb_projections.py [--sims 20000]
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, mlb_projections  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lahman-dir", default=os.path.join("data", "raw", "lahman"))
    parser.add_argument("--data-dir", default="docs/data")
    parser.add_argument("--sims", type=int, default=config.MLB_PROJECTION_SIMS)
    args = parser.parse_args()

    schedule_path = os.path.join(args.data_dir, "team_schedule.csv")
    if not os.path.exists(schedule_path):
        print("No team schedule file - nothing to write.")
        return
    data = mlb_projections.build(args.lahman_dir, pd.read_csv(schedule_path), args.sims)
    if data is None:
        print("The season in the schedule file is still being played - projections left as they are.")
        return
    with open(os.path.join(args.data_dir, "mlb_projections.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    best = max(data["teams"], key=lambda t: t["projected_wins"])
    print(f"Wrote {data['season']} projections: {data['sims']} seasons; most wins {best['team']} {best['projected_wins']}.")


if __name__ == "__main__":
    main()
