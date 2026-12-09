"""Writes docs/data/nfl_form.json - every team's running rating, game by
game since 2020, and its trend - for the "Team form since 2020" charts on
the NFL Stats tab (src/mlb_metrics/nfl_form.py has the method and the
why; docs/nfl_form.js draws it).

Usage:
  python scripts/build_nfl_form.py [--season 2026]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mlb_metrics import config, nfl_form  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.NFL_RAW_DATA_DIR)
    parser.add_argument("--data-dir", default="docs/data")
    parser.add_argument("--season", type=int, default=config.NFL_SEASON)
    args = parser.parse_args()
    data = nfl_form.build(args.raw_dir, args.season)
    if data is None:
        print("No play-by-play on disk - nothing to write.")
        return
    with open(os.path.join(args.data_dir, "nfl_form.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    top = data["teams"][0]
    print(f"Wrote team form: {len(data['teams'])} teams since {data['first_season']}, through week {data['through_week']} of {data['season']}; "
          f"best {top['team']} {top['rating']:+.3f}.")


if __name__ == "__main__":
    main()
