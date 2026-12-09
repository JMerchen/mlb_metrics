"""How fast should a team's running rating move, how much should it keep
between seasons - and does its trend say anything its level does not?

Why (2026-12-10, user request: a rating that starts every team at zero in
2020, moves with each game, is pulled toward the mean between seasons,
and can be read as a trend with a score). The standing rule: test the
settings, and test what the page would let a reader believe - here, that
a team "trending up" is about to do better than its rating says.

What it does, on every game since 2020 (2020 itself only warms the
ratings up; 2021 on is scored):

1. **Settings.** For each share of the surprise a game moves a rating by
   and each share kept between seasons, the gap in two teams' ratings is
   scored against the game's net EPA per play.
2. **In points.** What a rating gap is worth on the scoreboard, and how
   often the better-rated team won.
3. **The trend.** The next game is regressed on the rating gap and on the
   gap in what each team's last few games added up to. If trending teams
   outrun their ratings, the second number is above zero.

RESULT (2026-12-10; 1,552 games 2021-2026):
  share a game / kept between seasons    misses the next game's net EPA per play by
  (calling every game even)               0.2717
  0.04 / 0.5                              0.2528
  0.06 / 0.5                              0.2505
  0.075 / 0.4                             0.2502
  0.075 / 0.5                             0.2500   <- adopted
  0.075 / 0.6                             0.2500
  0.09 / 0.5                              0.2501
  0.12 / 0.5                              0.2517
  0.075 / 0.8                             0.2511
  0.075 / 1.0 (no pull)                   0.2538
  A flat stretch: anything from 0.06 to 0.1 a game and 0.4 to 0.6 kept is
  within 0.0005. Keeping everything between seasons is clearly worse - the
  pull toward average is real.
  A tenth of a point of rating gap (10 points per 100 plays) is worth 5.2
  points of margin; the better-rated team won 62.2% of the games.
  The trend adds nothing. With the rating gap in, the gap in the last 3,
  4, 6 or 8 games' changes has a coefficient of -0.05, 0.00, +0.03 and
  -0.01 (p 0.73, 0.98, 0.78, 0.92); on the scoreboard, under a point with
  p 0.88 or worse. A rating already holds what a team's recent games
  showed - a rising team is rated higher, and that is all its rise says.

Usage:
    python scripts/backtest_nfl_form.py
"""

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mlb_metrics import config, nfl_form  # noqa: E402

SHARES = (0.04, 0.06, 0.075, 0.09, 0.1, 0.12)
KEEPS = (0.4, 0.5, 0.6, 0.8, 1.0)
TREND_GAMES = (3, 4, 6, 8)
SCORED_FROM = config.NFL_FORM_FIRST_SEASON + 1


def scored(games: pd.DataFrame, share: float, keep: float, trend_games: int = None) -> pd.DataFrame:
    """One row per scored game: the rating gap going in, the trend gap,
    the home team's net EPA per play and its margin."""
    history = nfl_form.add_trend(nfl_form.run_ratings(games, share, keep), trend_games)
    history["trend_before"] = history.groupby("team")["trend"].shift(1).fillna(0.0)
    home, away = history[history["home"] == 1].reset_index(drop=True), history[history["home"] == 0].reset_index(drop=True)
    out = pd.DataFrame({"season": home["season"], "gap": home["expected"], "trend": home["trend_before"] - away["trend_before"], "net": home["net"],
                        "margin": (games["home_points"] - games["away_points"]).to_numpy()})
    return out[out["season"] >= SCORED_FROM].dropna()


def main():
    games = nfl_form.load_games(os.path.join(os.path.dirname(__file__), "..", config.NFL_RAW_DATA_DIR), config.NFL_FORM_FIRST_SEASON, config.NFL_SEASON)
    base = scored(games, config.NFL_FORM_GAME_SHARE, config.NFL_FORM_SEASON_KEEP)
    print(f"RESULT ({pd.Timestamp.today().date()}; {len(base)} games {base['season'].min()}-{base['season'].max()})")
    print(f"  calling every game even misses the next game's net EPA per play by {np.sqrt((base['net'] ** 2).mean()):.4f}")
    print("  share a game / kept between seasons    misses by")
    rows = sorted((float(np.sqrt(((x["gap"] - x["net"]) ** 2).mean())), share, keep)
                  for share in SHARES for keep in KEEPS for x in [scored(games, share, keep)])
    for miss, share, keep in rows[:6] + rows[-3:]:
        print(f"  {share:<5} / {keep:<4}                          {miss:.4f}")
    fit = sm.OLS(base["margin"], sm.add_constant(base[["gap"]])).fit()
    decided = base[base["margin"] != 0]
    print(f"\n  Adopted ({config.NFL_FORM_GAME_SHARE} / {config.NFL_FORM_SEASON_KEEP}): a tenth of a point of rating gap is worth {fit.params['gap'] / 10:.1f} points of margin "
          f"(r {np.sqrt(fit.rsquared):.2f}); the better-rated team won {((decided['gap'] > 0) == (decided['margin'] > 0)).mean():.1%}.")
    print("  Does the trend add anything once the rating is known?")
    for n in TREND_GAMES:
        x = scored(games, config.NFL_FORM_GAME_SHARE, config.NFL_FORM_SEASON_KEEP, n)
        on_play = sm.OLS(x["net"], x[["gap", "trend"]]).fit()
        on_board = sm.OLS(x["margin"], sm.add_constant(x[["gap", "trend"]])).fit()
        print(f"  last {n} games: per play {on_play.params['trend']:+.3f} (p {on_play.pvalues['trend']:.2f}); "
              f"on the scoreboard {on_board.params['trend'] / 10:+.2f} points a tenth (p {on_board.pvalues['trend']:.2f})")


if __name__ == "__main__":
    main()
