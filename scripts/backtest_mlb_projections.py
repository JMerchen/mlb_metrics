"""How well can next season's wins be projected from past seasons alone,
and are the playoff chances built on that honest?

Why (2026-12-09, user request: "Build the MLB preseason win and playoff
projections"). The standing rule applies - test the number, don't take
it. A projection made in December cannot know the winter's trades and
signings, so the question is how much three seasons of results say about
the next one, and how unsure the answer should be.

What it does, on the 30-team era (1998 on; 2020's 60 games are used as an
input but never as a season to predict):

1. **Wins.** Each season from 2006 is projected several ways from
   earlier seasons only - everyone at .500, last year's record, last
   year's runs, and three seasons of records or of runs with weights
   fitted on the seasons before the one projected - and scored by how
   many wins (of 162) it misses by.
2. **How unsure.** What is left of the adopted projection's miss once the
   luck of a 162-game season is taken out is how far real talent sits
   from the projection: config.MLB_PROJECTION_TALENT_SD.
3. **Honest?** Each season from 2013 (today's divisions) is simulated
   from its own projection; the range said to hold 80% of win totals is
   checked against the real totals, and the playoff chances against who
   would have made a six-team field on the real standings.

RESULT (2026-12-09; 20 seasons 2006-2026 without 2020, 600 team-seasons,
each projected from earlier seasons only):
  projection                                      misses by (wins of 162)
  everyone at .500                                 11.86
  last year's record                               11.49
  last year's runs                                 11.13
  three seasons of records, fitted                 10.07
  three seasons of runs, fitted (adopted)           9.98
  three seasons of runs plus last year's record     9.97
  Weights on every season (2001-2026): 0.520, 0.131, -0.003 - last year
  four times the year before, the third season nothing. Runs beat
  records at every depth; adding last year's record to the runs adds
  nothing (the luck of close games does not come back).
  Of the 9.98, 6.34 is the luck of 162 games, leaving talent 7.7 wins
  (0.0477 in win rate) either side of the projection.
  Simulated 2013-2026 (390 team-seasons): the range said to hold 80% of
  win totals held 81.8%. Playoff chance against a six-team field on the
  real standings: said 13%: 19% made it (95 teams); 30%: 35% (94); 51%:
  45% (89); 69%: 62% (79); 86%: 88% (16). Brier 0.202 against 0.240 for
  giving everyone 40%. A little too sure in the middle, each band inside
  what 80-95 teams can show; a wider talent spread (0.065) scores a hair
  better there (log loss 0.5745 against 0.5793) but makes the 80% range
  hold 88%, so the measured spread is kept.

Usage:
    python scripts/backtest_mlb_projections.py [--sims 2000]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mlb_metrics import mlb_projections as mp  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIRST_SEASON = 1998
SKIP = {2020}
BANDS = (0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001)


def fit_weights(table: pd.DataFrame, columns: list) -> np.ndarray:
    """Least squares, no constant: a team at .500 for three seasons is projected at .500."""
    return np.linalg.lstsq(table[columns].to_numpy(), table["actual"].to_numpy() - 0.5, rcond=None)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=2000)
    args = parser.parse_args()

    schedule = pd.read_csv(os.path.join(ROOT, "docs", "data", "team_schedule.csv"))
    seasons = mp.all_seasons(os.path.join(ROOT, "data", "raw", "lahman"), schedule)
    seasons = seasons[seasons["season"] >= FIRST_SEASON]
    last = int(seasons["season"].max())
    rows = []
    for target in range(FIRST_SEASON + 3, last + 1):
        if target in SKIP:
            continue
        runs, records = mp.projection_inputs(seasons, target, "run_rate"), mp.projection_inputs(seasons, target, "win_rate")
        actual = seasons[seasons["season"] == target].set_index("team")["win_rate"].reindex(mp.TEAMS)
        frame = runs.add_prefix("runs_").join(records.add_prefix("record_"))
        frame["actual"], frame["season"], frame["team"] = actual, target, frame.index
        rows.append(frame.dropna(subset=["actual"]))
    table = pd.concat(rows, ignore_index=True)

    run_columns, record_columns = ["runs_back1", "runs_back2", "runs_back3"], ["record_back1", "record_back2", "record_back3"]
    scored = []
    for target in sorted(table["season"].unique()):
        earlier, now = table[table["season"] < target], table[table["season"] == target].copy()
        if earlier["season"].nunique() < 5:
            continue
        now["even"] = 0.5
        now["last_record"] = 0.5 + now["record_back1"]
        now["last_runs"] = 0.5 + now["runs_back1"]
        now["three_records"] = 0.5 + now[record_columns].to_numpy() @ fit_weights(earlier, record_columns)
        now["three_runs"] = 0.5 + now[run_columns].to_numpy() @ fit_weights(earlier, run_columns)
        now["runs_and_record"] = 0.5 + now[run_columns + ["record_back1"]].to_numpy() @ fit_weights(earlier, run_columns + ["record_back1"])
        scored.append(now)
    scored = pd.concat(scored, ignore_index=True)
    names = {"even": "everyone at .500", "last_record": "last year's record", "last_runs": "last year's runs",
             "three_records": "three seasons of records, fitted", "three_runs": "three seasons of runs, fitted (adopted)",
             "runs_and_record": "three seasons of runs plus last year's record"}
    print(f"RESULT ({pd.Timestamp.today().date()}; {scored['season'].nunique()} seasons {scored['season'].min()}-{scored['season'].max()} "
          f"without {sorted(SKIP)}, {len(scored)} team-seasons; each projected from earlier seasons only)")
    print("  projection                                      misses by (wins of 162, root mean square)   mean miss")
    for key, name in names.items():
        miss = (scored[key] - scored["actual"]) * mp.SEASON_GAMES
        print(f"  {name:<46}  {np.sqrt((miss ** 2).mean()):>6.2f}                                    {miss.abs().mean():.2f}")

    weights = fit_weights(table, run_columns)
    residual = scored["three_runs"] - scored["actual"]
    luck = (scored["three_runs"] * (1 - scored["three_runs"]) / mp.SEASON_GAMES).mean()
    talent_sd = float(np.sqrt(max(residual.var() - luck, 0)))
    print(f"\n  Weights fitted on every season ({table['season'].min()}-{table['season'].max()}): "
          f"{weights[0]:.3f}, {weights[1]:.3f}, {weights[2]:.3f} of last year's, the year before's and the one before that's gap from .500.")
    print(f"  The adopted projection misses by {residual.std() * mp.SEASON_GAMES:.2f} wins; {np.sqrt(luck) * mp.SEASON_GAMES:.2f} of that is the luck of 162 games, "
          f"leaving talent {talent_sd * mp.SEASON_GAMES:.2f} wins ({talent_sd:.4f} in win rate) either side of the projection.")

    # ---- simulated: is the range honest, and the playoff chances? ----
    pairs = mp.pairings(schedule)
    checks = []
    for target in sorted(scored["season"].unique()):
        if target < 2013:
            continue
        now = scored[scored["season"] == target].set_index("team").reindex(mp.TEAMS)
        sim = mp.simulate(now["three_runs"].to_numpy(), pairs, args.sims, seed=target, talent_sd=talent_sd, playoffs=False)
        real = seasons[seasons["season"] == target].set_index("team").reindex(mp.TEAMS)
        # Who a six-team field would have taken on the real standings (ties by runs).
        order = real.assign(i=range(len(real))).sort_values(["win_rate", "run_rate"], ascending=False)
        made = np.zeros(len(mp.TEAMS), dtype=bool)
        for league in range(2):
            clubs = order[mp.LEAGUE_OF[order["i"]] == league]
            winners = clubs.groupby(mp.DIVISION_OF[clubs["i"]]).head(1)
            made[winners["i"]] = True
            made[clubs[~clubs["i"].isin(winners["i"])].head(3)["i"]] = True
        for t, team in enumerate(mp.TEAMS):
            wins = sim["wins"][:, t]
            real_wins = real["win_rate"].iloc[t] * mp.SEASON_GAMES
            checks.append({"season": target, "team": team, "playoffs": sim["made"][:, t].mean(), "made": bool(made[t]),
                           "inside": np.percentile(wins, 10) <= real_wins <= np.percentile(wins, 90)})
    checks = pd.DataFrame(checks)
    print(f"\n  Simulated, {checks['season'].nunique()} seasons {checks['season'].min()}-{checks['season'].max()} ({len(checks)} team-seasons, {args.sims} seasons each):")
    print(f"  the range said to hold 80% of win totals held {checks['inside'].mean():.1%} of the real ones.")
    print("  Playoff chance (a six-team field on the real standings):")
    print("  we said        teams   average said   made it")
    for low, high in zip(BANDS[:-1], BANDS[1:]):
        band = checks[(checks["playoffs"] >= low) & (checks["playoffs"] < high)]
        if len(band):
            print(f"  {low:>4.0%}-{min(high, 1):<4.0%}     {len(band):>5}   {band['playoffs'].mean():>11.1%}   {band['made'].mean():>7.1%}")
    base = checks["made"].mean()
    print(f"  Brier {((checks['playoffs'] - checks['made']) ** 2).mean():.4f} against {base * (1 - base):.4f} for giving every team {base:.0%}.")


if __name__ == "__main__":
    main()
