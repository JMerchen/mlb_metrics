"""Writes docs/data/nfl_playoff_odds.json - every team's chance of the
playoffs, its division, the top seed and the title, and this week's games
by how much each one moves the playoff picture - for the Playoffs tab on
the NFL page and the "most at stake" list on Today
(src/mlb_metrics/nfl_playoffs.py has the method and the why;
docs/nfl_playoffs.js draws it).

Usage:
  python scripts/build_nfl_playoff_odds.py [--season 2026] [--sims 20000]
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, nfl_playoffs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.NFL_RAW_DATA_DIR)
    parser.add_argument("--data-dir", default="docs/data")
    parser.add_argument("--season", type=int, default=config.NFL_SEASON)
    parser.add_argument("--sims", type=int, default=config.NFL_PLAYOFF_SIMS)
    args = parser.parse_args()

    schedules = nfl_playoffs.load_schedules(args.raw_dir)
    picks_path = os.path.join(args.data_dir, "nfl_game_picks_picks.csv")
    picks = pd.read_csv(picks_path) if os.path.exists(picks_path) else None
    if picks is not None:
        picks = picks[(picks["season"] == args.season) & (picks["status"] == "pending")]
    data = nfl_playoffs.build(schedules, args.season, picks, args.sims)
    if data is None:
        print(f"No {args.season} schedule on disk - nothing to write.")
        return
    with open(os.path.join(args.data_dir, "nfl_playoff_odds.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"Wrote {args.season} playoff odds: {data['games_left']} games left ({data['priced_by_picks']} priced by this week's picks), "
          f"{len(data['games'])} of them this week, {data['sims']} seasons.")


if __name__ == "__main__":
    main()
