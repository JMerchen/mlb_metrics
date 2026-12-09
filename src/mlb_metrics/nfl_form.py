"""NFL team form over time: one running rating a team, game by game since
2020.

Why (2026-12-10, user request: "a time series analysis on the overall
blended epa of a team with 2020 being where each team starts at zero and
then each game impacting it from there ... some automatic degredation
between seasons (pulling them toward the mean). That way someone could
see how a team is trending and we could put a score to it").

How it works:

* **A game.** A team's showing in a game is its net EPA per play: what
  its offense made a play, less what the other offense made against it
  (scrimmage plays; nfl_totals.team_game_epa).
* **The rating.** Every team starts 2020 at zero - an average team. Going
  into a game the two ratings say what to expect: the gap between them.
  The surprise (what happened, less that) moves both teams, the winner of
  the surprise up and the other down by config.NFL_FORM_GAME_SHARE of
  it. So a rating is in net EPA per play against an average team, a win
  over a strong team counts for more than one over a weak team, and the
  league always averages zero.
* **Between seasons.** Each rating keeps config.NFL_FORM_SEASON_KEEP of
  itself: rosters turn over and the best and worst drift back.
* **The trend.** What the last config.NFL_FORM_TREND_GAMES games added up
  to (the offseason pull is not part of it), and a score for it: the
  share of all such stretches since 2020, any team, that added less - 50
  is flat, 90 is rising faster than nine stretches in ten.

scripts/backtest_nfl_form.py chose the two settings and found what the
page says about the trend: it shows where a team has come from, and once
its rating is known it says nothing more about its next game.

Home field is left out: over 2016-2026 the home team's net EPA per play
averaged -0.003, nothing, though it won by 1.7 points - its edge is in
kicks, penalties and turnovers more than in a play's value.

Not an input to any pick.
"""

import os

import numpy as np
import pandas as pd

from mlb_metrics import config, nfl_totals


def load_games(raw_dir: str, first_season: int, last_season: int) -> pd.DataFrame:
    """One row per regular-season game with play-by-play on disk, in the
    order played: season, week, gameday, home, away (today's codes), `net`
    (the home team's net EPA per play), home_points, away_points."""
    frames = []
    for season in range(first_season, last_season + 1):
        pbp_path = os.path.join(raw_dir, f"pbp_{season}.parquet")
        schedule_path = os.path.join(raw_dir, f"schedules_{season}.parquet")
        if not (os.path.exists(pbp_path) and os.path.exists(schedule_path)):
            continue
        schedule = pd.read_parquet(schedule_path)
        games = nfl_totals.team_game_epa(pd.read_parquet(pbp_path, columns=nfl_totals.PBP_COLUMNS), schedule)
        frames.append(games.merge(schedule[["game_id", "gameday"]], on="game_id", how="left"))
    if not frames:
        return pd.DataFrame(columns=["season", "week", "gameday", "game_id", "home", "away", "net", "home_points", "away_points"])
    return game_table(pd.concat(frames, ignore_index=True))


def game_table(team_games: pd.DataFrame) -> pd.DataFrame:
    """The same from team_game_epa's rows (two a game) with a `gameday`."""
    g = team_games.copy()
    g["team"], g["opp"] = nfl_totals._canonical(g["team"]), nfl_totals._canonical(g["opp"])
    g["per_play"] = g["epa_sum"] / g["plays"]
    other = g[["game_id", "team", "per_play", "points"]].rename(columns={"team": "opp", "per_play": "opp_per_play", "points": "opp_points"})
    both = g.merge(other, on=["game_id", "opp"])
    home = both[both["home"] == 1]
    out = pd.DataFrame({"season": home["season"].astype(int), "week": home["week"].astype(int), "gameday": home["gameday"].astype(str),
                        "game_id": home["game_id"], "home": home["team"], "away": home["opp"], "net": home["per_play"] - home["opp_per_play"],
                        "home_points": home["points"], "away_points": home["opp_points"]})
    return out.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)


def run_ratings(games: pd.DataFrame, game_share: float = None, season_keep: float = None) -> pd.DataFrame:
    """Every team's rating through `games` (load_games' rows, from the
    first season on - every team starts it at zero). One row per
    team-game: season, week, gameday, team, opp, home, `net` (its net EPA
    per play that day), `expected` (the gap in ratings going in),
    `before`, `after`, and `change` (after less before: what the game did
    to it). The pull between seasons sits between one row's `after` and
    the next season's first `before`."""
    share = config.NFL_FORM_GAME_SHARE if game_share is None else game_share
    keep = config.NFL_FORM_SEASON_KEEP if season_keep is None else season_keep
    ratings, last, rows = {}, None, []
    for season, week, gameday, home, away, net in zip(games["season"], games["week"], games["gameday"], games["home"], games["away"], games["net"]):
        if last is not None and season != last:
            ratings = {team: value * keep for team, value in ratings.items()}
        last = season
        home_before, away_before = ratings.get(home, 0.0), ratings.get(away, 0.0)
        expected = home_before - away_before
        move = share * (net - expected)
        ratings[home], ratings[away] = home_before + move, away_before - move
        rows.append((season, week, gameday, home, away, 1, net, expected, home_before, home_before + move, move))
        rows.append((season, week, gameday, away, home, 0, -net, -expected, away_before, away_before - move, -move))
    return pd.DataFrame(rows, columns=["season", "week", "gameday", "team", "opp", "home", "net", "expected", "before", "after", "change"])


def add_trend(history: pd.DataFrame, games: int = None) -> pd.DataFrame:
    """`history` with `trend` - what the team's last `games` games (this
    one included) added up to - and `trend_score`: the share of all such
    stretches, any team, that added less, 0 to 100. A team's first games
    count what it has played so far."""
    n = config.NFL_FORM_TREND_GAMES if games is None else games
    out = history.copy()
    out["trend"] = out.groupby("team")["change"].transform(lambda change: change.rolling(n, min_periods=1).sum())
    full = out[out.groupby("team").cumcount() >= n - 1]["trend"].to_numpy()
    spread = np.sort(full if len(full) else out["trend"].to_numpy())
    out["trend_score"] = np.round(100.0 * (np.searchsorted(spread, out["trend"].to_numpy(), side="left")
                                           + np.searchsorted(spread, out["trend"].to_numpy(), side="right")) / (2.0 * len(spread))).astype(int)
    return out


def build(raw_dir: str, season: int, first_season: int = None) -> dict | None:
    """The page's data: each team's games since `first_season` (its rating
    after each), and where it stands now. None with no games on disk."""
    first = config.NFL_FORM_FIRST_SEASON if first_season is None else first_season
    games = load_games(raw_dir, first, season)
    if games.empty:
        return None
    history = add_trend(run_ratings(games))
    latest = history.groupby("team").tail(1).set_index("team")
    this_season = history[history["season"] == history["season"].max()]
    started = this_season.groupby("team")["before"].first()
    order = latest["after"].rank(ascending=False, method="min").astype(int)
    teams = []
    for team, row in latest.sort_values("after", ascending=False).iterrows():
        rows = history[history["team"] == team]
        teams.append({
            "team": team, "rank": int(order[team]), "rating": round(float(row["after"]), 4),
            "trend": round(float(row["trend"]), 4), "trend_score": int(row["trend_score"]),
            "season_change": round(float(row["after"] - started.get(team, row["after"])), 4),
            # [season, week, day, opponent, at home, net EPA per play that day, rating after it]
            "games": [[int(s), int(w), d, o, int(h), round(float(n), 3), round(float(a), 4)]
                      for s, w, d, o, h, n, a in zip(rows["season"], rows["week"], rows["gameday"], rows["opp"], rows["home"], rows["net"], rows["after"])],
        })
    return {"first_season": int(first), "season": int(history["season"].max()), "through_week": int(this_season["week"].max()),
            "game_share": config.NFL_FORM_GAME_SHARE, "season_keep": config.NFL_FORM_SEASON_KEEP, "trend_games": config.NFL_FORM_TREND_GAMES,
            "teams": teams}
