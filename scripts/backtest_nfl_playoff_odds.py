"""Are the NFL playoff odds honest, and how much should a simulated
season let ratings move?

Why (2026-12-09, user request via a design review: "If you hold each
team's rating fixed for the rest of the season, the odds will come out
too confident ... show whether a '70%' playoff chance actually comes true
70% of the time"). The user's standing rule applies: test it, don't take
the number because someone said it.

Two checks:

1. **Seeding.** nfl_playoffs.Season seeds every real season since the
   2002 realignment from its final results; the script compares the
   playoff clubs and the first-round pairings with what the league did.
2. **Calibration.** For each season and several points in it, the games
   after that point are hidden, Elo ratings are taken as they stood, the
   rest is simulated under each setting of the two uncertainty knobs
   (config.NFL_PLAYOFF_RATING_SD, config.NFL_PLAYOFF_SIM_K), and each
   team's playoff chance is scored against whether it got in.

RESULT (2026-12-09; 24 seasons 2002-2025, after weeks 4, 8, 11, 13, 15,
1,000 seasons each; 3,840 team-chances a setting):
  Seeding: 48 of 48 conference-seasons seeded exactly as the league did.
  start off by / moves a game   log loss   said 80-95%: made    said 5-20%: made
     0 / 0                      0.3523     88.4%: 81.6%         11.5%: 19.2%
     0 / 45                     0.3417     87.7%: 85.5%         11.5%: 15.0%
    90 / 0                      0.3409     88.1%: 85.7%         11.4%: 14.0%
   130 / 0                      0.3395     87.7%: 88.2%         11.5%: 11.5%   <- adopted
   170 / 0                      0.3410     87.5%: 90.8%         11.8%:  8.9%
    90 / 45                     0.3408     87.6%: 88.4%         11.7%: 12.4%
   130 / 25                     0.3403     87.6%: 89.4%         11.6%: 10.3%
   130 / 45                     0.3422     87.5%: 89.5%         11.8%:  9.6%
   170 / 45                     0.3441     87.9%: 91.1%         11.8%:  8.1%
   210 / 45                     0.3472     88.3%: 93.0%         12.3%:  6.9%
  Ratings held still are too sure at both ends. Starting each team 130
  Elo points off is best and honest in every band:
    we said     teams   average said   made it
     0-5%        1016       0.9%         0.9%
     5-20%        589      11.5%        11.5%
    20-40%        545      29.3%        30.5%
    40-60%        506      49.6%        49.0%
    60-80%        407      69.7%        67.8%
    80-95%        346      87.7%        88.2%
    95-100%       431      98.9%        99.3%
  Moving ratings game by game on top of that does not help at any size
  and past it the odds turn too unsure - so the reviewer's "nudge ratings
  within each simulated season" is right about the problem, and the
  starting offset alone is the fix that scores best here.
  By week (log loss): after 4 0.491, after 8 0.405, after 11 0.322,
  after 13 0.281, after 15 0.198.

Usage:
    python scripts/backtest_nfl_playoff_odds.py [--sims 1000] [--first 2002] [--last 2025] [--out odds.csv]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mlb_metrics import config, nfl_playoffs, nfl_team_strength  # noqa: E402
from mlb_metrics.nfl_player_value import TEAM_ALIASES  # noqa: E402

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "nfl")
# Weeks after which the odds are taken.
CHECKPOINTS = (4, 8, 11, 13, 15)
# (rating_sd, sim_k): fixed ratings first, then each knob alone, then both.
SETTINGS = ((0, 0), (0, 45), (90, 0), (130, 0), (170, 0), (90, 45), (130, 25), (130, 45), (130, 70), (170, 25), (170, 45), (170, 70), (210, 45))
BANDS = (0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001)


def check_seeding(schedules: pd.DataFrame, first: int, last: int) -> tuple:
    """(conference-seasons seeded as the league did, conference-seasons)."""
    right = total = 0
    for season in range(first, last + 1):
        games = nfl_playoffs.season_games(schedules, season)
        post = schedules[(schedules["season"] == season) & (schedules["game_type"] != "REG")]
        if games.empty or post.empty or games["home_win"].isna().any():
            continue
        wins, played = nfl_playoffs.head_to_head_tables(games, games["home_win"].to_numpy(dtype=np.float32)[None, :])
        table = nfl_playoffs.Season(wins[0], played)
        n = nfl_playoffs.playoff_teams(season)
        canon = lambda teams: teams.replace(TEAM_ALIASES)
        clubs = set(canon(post["home_team"])) | set(canon(post["away_team"]))
        first_round = post[post["game_type"] == "WC"]
        for conference in range(2):
            order = [nfl_playoffs.TEAMS[t] for t in table.seed(conference, n)]
            real = {t for t in clubs if nfl_playoffs.CONFERENCE_OF[nfl_playoffs.INDEX[t]] == conference}
            pairs = [(1, 6), (2, 5), (3, 4)] if n == 7 else [(2, 5), (3, 4)]
            expected = {(order[a], order[b]) for a, b in pairs}
            got = {(h, a) for h, a in zip(canon(first_round["home_team"]), canon(first_round["away_team"]))
                   if nfl_playoffs.CONFERENCE_OF[nfl_playoffs.INDEX[h]] == conference}
            total += 1
            right += set(order) == real and expected == got
            if not (set(order) == real and expected == got):
                print(f"  {season} {nfl_playoffs.CONFERENCES[conference]}: ours {order}, real first round {sorted(got)}")
    return right, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--first", type=int, default=2002)
    parser.add_argument("--last", type=int, default=2025)
    parser.add_argument("--out", help="Also write every team-chance to this CSV.")
    args = parser.parse_args()

    schedules = nfl_playoffs.load_schedules(RAW)
    right, total = check_seeding(schedules, args.first, args.last)
    print(f"Seeding: {right} of {total} conference-seasons seeded exactly as the league did ({args.first}-{args.last}).")

    rows = []
    for season in range(args.first, args.last + 1):
        full = nfl_playoffs.season_games(schedules, season)
        post = schedules[(schedules["season"] == season) & (schedules["game_type"] != "REG")]
        if full.empty or post.empty or full["home_win"].isna().any():
            continue
        wins, played = nfl_playoffs.head_to_head_tables(full, full["home_win"].to_numpy(dtype=np.float32)[None, :])
        table = nfl_playoffs.Season(wins[0], played)
        n = nfl_playoffs.playoff_teams(season)
        made = np.zeros(len(nfl_playoffs.TEAMS), dtype=bool)
        division = np.zeros(len(nfl_playoffs.TEAMS), dtype=bool)
        for conference in range(2):
            order = table.seed(conference, n)
            made[order] = True
            division[order[:4]] = True
        for week in CHECKPOINTS:
            before = schedules[(schedules["season"] < season) | ((schedules["season"] == season) & (schedules["week"] <= week))]
            elo = nfl_team_strength.compute_elo_ratings(before, current_season=season)
            ratings = np.array([elo.get(team, config.NFL_ELO_START) for team in nfl_playoffs.TEAMS])
            games = full.copy()
            games.loc[games["week"] > week, "home_win"] = np.nan
            for rating_sd, sim_k in SETTINGS:
                sim = nfl_playoffs.simulate(games, ratings, season, args.sims, seed=season * 100 + week,
                                            rating_sd=rating_sd, sim_k=sim_k, playoffs=False)
                for t, team in enumerate(nfl_playoffs.TEAMS):
                    rows.append({"season": season, "week": week, "rating_sd": rating_sd, "sim_k": sim_k, "team": team,
                                 "playoffs": sim["made"][:, t].mean(), "made": bool(made[t]),
                                 "division_title": sim["division"][:, t].mean(), "won_division": bool(division[t])})
        print(f"  {season} done", flush=True)

    d = pd.DataFrame(rows)
    if args.out:
        d.to_csv(args.out, index=False)

    def loss(p, y, sims):
        p = np.clip(p, 0.5 / sims, 1 - 0.5 / sims)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    print(f"\nRESULT ({pd.Timestamp.today().date()}; {d['season'].nunique()} seasons {d['season'].min()}-{d['season'].max()}, "
          f"after weeks {', '.join(map(str, CHECKPOINTS))}, {args.sims} seasons each; {len(d) // len(SETTINGS)} team-chances a setting)")
    print("  start off by / moves a game   log loss   Brier   said 80-95%: made   said 5-20%: made   division log loss")
    for (rating_sd, sim_k), g in d.groupby(["rating_sd", "sim_k"], sort=False):
        high, low = g[(g["playoffs"] >= 0.8) & (g["playoffs"] < 0.95)], g[(g["playoffs"] >= 0.05) & (g["playoffs"] < 0.2)]
        print(f"  {rating_sd:>4} / {sim_k:<4}                 {loss(g['playoffs'], g['made'], args.sims):.4f}    {((g['playoffs'] - g['made']) ** 2).mean():.4f}"
              f"   {high['made'].mean():.3f} (said {high['playoffs'].mean():.3f}, n={len(high)})   {low['made'].mean():.3f} (said {low['playoffs'].mean():.3f}, n={len(low)})"
              f"   {loss(g['division_title'], g['won_division'], args.sims):.4f}")
    best = min(SETTINGS, key=lambda s: loss(*[d[(d["rating_sd"] == s[0]) & (d["sim_k"] == s[1])][c] for c in ("playoffs", "made")], args.sims))
    g = d[(d["rating_sd"] == best[0]) & (d["sim_k"] == best[1])]
    print(f"\n  Lowest log loss: start off by {best[0]}, move {best[1]} a game. Its playoff chances by band:")
    print("  we said        teams   average said   made it")
    for low, high in zip(BANDS[:-1], BANDS[1:]):
        band = g[(g["playoffs"] >= low) & (g["playoffs"] < high)]
        if len(band):
            print(f"  {low:>4.0%}-{min(high, 1):<4.0%}     {len(band):>5}   {band['playoffs'].mean():>11.1%}   {band['made'].mean():>7.1%}")
    print("  By week (log loss):  " + "  ".join(f"after {w}: {loss(x['playoffs'], x['made'], args.sims):.3f}" for w, x in g.groupby("week")))


if __name__ == "__main__":
    main()
