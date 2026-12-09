"""MLB preseason projections: next season's wins and playoff chances.

Why (2026-12-09, user request after the NFL playoff odds: "Build the MLB
preseason win and playoff projections" - the design review's "the same
machinery would carry over to MLB in spring as preseason win and playoff
projections, so it would cover the off-season gap").

How it works:

* **How good is each team?** A team's talent for next season is a win
  rate: league average plus a share of how far its last three seasons
  sat from average, the latest counting most (config.MLB_PROJECTION_WEIGHTS).
  Each season is read through its runs, not its record (the
  "Pythagorean" rate, runs scored and allowed through
  mlb_war.PYTHAGOREAN_EXPONENT): a record carries the luck of close
  games, which does not come back the next year. The weights are fitted
  on 1998-2025 and checked a season at a time
  (scripts/backtest_mlb_projections.py).
* **How sure is that?** Not very: the same backtest measures how far real
  talent sits from the projection (config.MLB_PROJECTION_TALENT_SD, in
  win rate). Every simulated season draws each team's talent from that
  spread first - the lesson from the NFL playoff odds, where ratings held
  still made the odds too sure.
* **The season.** Next season's schedule is not used: the league's
  schedule has had the same shape since 2023 (13 games against each
  division rival, 6 or 7 against the rest of the league, 46 against the
  other league), so the last season's game list stands in for it. Each
  pairing's games are drawn at once from the two teams' talent and home
  field (config.MLB_HOME_WIN_RATE).
* **The playoffs.** Six teams a league - three division winners and three
  wild cards - seeded by record, with ties broken head-to-head, then by
  division record, then by record in the league (after that the league
  looks at the last half of league games; here, a coin). The top two
  division winners sit out the best-of-three first round; then best of
  five, seven and seven, with home field to the better seed (in the
  World Series, the better record).

Nothing here knows about trades, signings or injuries: in December a
roster is not settled, and the test of this method is against real
seasons in which those things happened anyway. Not an input to any pick.
"""

import os

import numpy as np
import pandas as pd

from mlb_metrics import config
from mlb_metrics.mlb_war import DIVISIONS, PYTHAGOREAN_EXPONENT

TEAMS = [team for teams in DIVISIONS.values() for team in teams]
INDEX = {team: i for i, team in enumerate(TEAMS)}
DIVISION_OF = np.array([d for d, teams in enumerate(DIVISIONS.values()) for _ in teams])
LEAGUE_OF = DIVISION_OF // 3                 # DIVISIONS lists the AL's three, then the NL's
SAME_DIVISION = (DIVISION_OF[:, None] == DIVISION_OF[None, :]).astype(float)
SAME_LEAGUE = (LEAGUE_OF[:, None] == LEAGUE_OF[None, :]).astype(float)
LEAGUES = ["AL", "NL"]
PLAYOFF_TEAMS = 6
SEASON_GAMES = 162

# The history tables' team codes (and codes of franchises that have moved) -> today's.
HISTORY_CODES = {"ANA": "LAA", "CAL": "LAA", "ARI": "AZ", "CHA": "CWS", "CHN": "CHC", "FLO": "MIA", "KCA": "KC", "LAN": "LAD",
                 "MON": "WSH", "NYA": "NYY", "NYN": "NYM", "OAK": "ATH", "SDN": "SD", "SFN": "SF", "SLN": "STL", "TBA": "TB", "WAS": "WSH"}


def pythagorean(scored, allowed):
    """The win rate a team's runs usually make."""
    scored, allowed = np.asarray(scored, dtype=float), np.asarray(allowed, dtype=float)
    return scored ** PYTHAGOREAN_EXPONENT / (scored ** PYTHAGOREAN_EXPONENT + allowed ** PYTHAGOREAN_EXPONENT)


def history_seasons(lahman_dir: str) -> pd.DataFrame:
    """One row per (season, team) from the history tables: wins, losses,
    runs scored and allowed, under today's team codes."""
    pitching = pd.read_parquet(os.path.join(lahman_dir, "pitching.parquet"), columns=["yearID", "teamID", "W", "L", "R"])
    batting = pd.read_parquet(os.path.join(lahman_dir, "batting.parquet"), columns=["yearID", "teamID", "R"])
    allowed = pitching.groupby(["yearID", "teamID"]).agg(wins=("W", "sum"), losses=("L", "sum"), runs_allowed=("R", "sum"))
    scored = batting.groupby(["yearID", "teamID"])["R"].sum().rename("runs_scored")
    out = allowed.join(scored).reset_index().rename(columns={"yearID": "season"})
    out["team"] = out["teamID"].replace(HISTORY_CODES)
    return out[["season", "team", "wins", "losses", "runs_scored", "runs_allowed"]]


def schedule_season(schedule: pd.DataFrame) -> pd.DataFrame:
    """The same row per team from the site's schedule file (one row per
    team-game: team, date, runs_for, runs_against, result) - for a season
    the history tables do not have yet."""
    played = schedule.dropna(subset=["runs_for", "runs_against"])
    season = int(pd.to_datetime(played["date"]).dt.year.mode().iloc[0])
    by_team = played.groupby("team").agg(wins=("result", lambda r: int((r == "W").sum())), losses=("result", lambda r: int((r == "L").sum())),
                                         runs_scored=("runs_for", "sum"), runs_allowed=("runs_against", "sum")).reset_index()
    by_team.insert(0, "season", season)
    return by_team


def all_seasons(lahman_dir: str, schedule: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every season on hand, the schedule file's added when it is newer
    than the history tables and complete."""
    seasons = history_seasons(lahman_dir)
    if schedule is not None and len(schedule):
        latest = schedule_season(schedule)
        complete = (latest["wins"] + latest["losses"]).min() >= SEASON_GAMES - 3
        if complete and latest["season"].iloc[0] > seasons["season"].max():
            seasons = pd.concat([seasons, latest], ignore_index=True)
    seasons["win_rate"] = seasons["wins"] / (seasons["wins"] + seasons["losses"])
    seasons["run_rate"] = pythagorean(seasons["runs_scored"], seasons["runs_allowed"])
    return seasons


def projection_inputs(seasons: pd.DataFrame, target: int, value: str = "run_rate") -> pd.DataFrame:
    """For each of today's teams, how far above .500 it sat in the three
    seasons before `target` (`back1` the latest). A team missing a season
    is put at average for it."""
    wide = seasons[seasons["team"].isin(TEAMS)].pivot_table(index="team", columns="season", values=value)
    out = pd.DataFrame(index=TEAMS)
    for k in (1, 2, 3):
        out[f"back{k}"] = (wide[target - k] if target - k in wide.columns else pd.Series(0.5, index=wide.index)).reindex(TEAMS).fillna(0.5) - 0.5
    return out


def project(seasons: pd.DataFrame, target: int, weights=None) -> pd.Series:
    """Each team's projected win rate for `target`."""
    weights = config.MLB_PROJECTION_WEIGHTS if weights is None else weights
    inputs = projection_inputs(seasons, target)
    return 0.5 + inputs["back1"] * weights[0] + inputs["back2"] * weights[1] + inputs["back3"] * weights[2]


def pairings(schedule: pd.DataFrame) -> pd.DataFrame:
    """The season's shape from a schedule file: one row per (home, away)
    with how many games (`games`), as TEAMS indexes."""
    home = schedule[schedule["home"] == 1]
    counts = home.groupby(["team", "opponent"]).size().rename("games").reset_index()
    counts = counts[counts["team"].isin(TEAMS) & counts["opponent"].isin(TEAMS)]
    return pd.DataFrame({"home": counts["team"].map(INDEX).to_numpy(), "away": counts["opponent"].map(INDEX).to_numpy(), "games": counts["games"].to_numpy()})


def game_probability(home_talent, away_talent, home_rate: float = None):
    """The home team's chance in one game, from the two teams' win rates
    against an average team (the "log5" rule) and home field."""
    rate = config.MLB_HOME_WIN_RATE if home_rate is None else home_rate
    odds = (home_talent / (1 - home_talent)) / (away_talent / (1 - away_talent)) * (rate / (1 - rate))
    return odds / (1 + odds)


def simulate_seasons(talent: np.ndarray, pairs: pd.DataFrame, n_sims: int, rng: np.random.Generator, talent_sd: float = None):
    """(`wins` [sims, team, team]: games team i won from team j; `played`
    [team, team]; `drawn` [sims, team]: each simulated season's talent)."""
    talent_sd = config.MLB_PROJECTION_TALENT_SD if talent_sd is None else talent_sd
    n = len(TEAMS)
    drawn = np.clip(np.asarray(talent, dtype=float)[None, :] + rng.normal(0.0, talent_sd, size=(n_sims, n)), 0.2, 0.8)
    wins = np.zeros((n_sims, n, n), dtype=np.float32)
    played = np.zeros((n, n))
    for home, away, games in zip(pairs["home"], pairs["away"], pairs["games"]):
        won = rng.binomial(int(games), game_probability(drawn[:, home], drawn[:, away]))
        wins[:, home, away] += won
        wins[:, away, home] += games - won
        played[home, away] += games
        played[away, home] += games
    return wins, played, drawn


class Standings:
    """One simulated season, ready to seed."""

    def __init__(self, wins: np.ndarray, played: np.ndarray, rng: np.random.Generator | None, tables: dict):
        self.wins, self.played, self.rng = wins, played, rng
        self.rate, self.division, self.league = tables["rate"], tables["division"], tables["league"]

    def best(self, clubs) -> int:
        """First among `clubs` level on record: head-to-head among them,
        division record, record in the league, then a coin. When a step
        drops some clubs the rest start again."""
        clubs = list(clubs)
        while len(clubs) > 1:
            sub_w, sub_g = self.wins[np.ix_(clubs, clubs)].sum(axis=1), self.played[np.ix_(clubs, clubs)].sum(axis=1)
            steps = ([np.round(sub_w / sub_g, 6)] if (sub_g > 0).all() else []) + [self.division[clubs], self.league[clubs]]
            for values in steps:
                top = values.max()
                keep = [club for club, value in zip(clubs, values) if value >= top - 1e-9]
                if len(keep) < len(clubs):
                    clubs = keep
                    break
            else:
                return int(self.rng.choice(clubs)) if self.rng is not None else int(min(clubs))
        return int(clubs[0])

    def _ordered(self, clubs) -> list:
        """`clubs` best record first, ties broken."""
        left, out = list(clubs), []
        while left:
            top = max(self.rate[c] for c in left)
            pick = self.best([c for c in left if self.rate[c] >= top - 1e-9])
            out.append(pick)
            left.remove(pick)
        return out

    def seed(self, league: int) -> list:
        """The league's six playoff clubs in seed order: three division
        winners by record, then three wild cards."""
        winners, others = [], []
        for division in range(league * 3, league * 3 + 3):
            members = list(np.flatnonzero(DIVISION_OF == division))
            top = max(self.rate[c] for c in members)
            winner = self.best([c for c in members if self.rate[c] >= top - 1e-9])
            winners.append(winner)
            others += [c for c in members if c != winner]
        seeds = self._ordered(winners)
        for _ in range(PLAYOFF_TEAMS - 3):
            top = max(self.rate[c] for c in others)
            pick = self.best([c for c in others if self.rate[c] >= top - 1e-9])
            seeds.append(pick)
            others.remove(pick)
        return seeds


def series_probability(better: float, worse: float, home_games: str) -> float:
    """The chance the team with home field wins a series. `home_games`:
    who is at home in each game, "H" the team with home field ("HHH" the
    first round, "HHAAH" best of five, "HHAAAHH" best of seven)."""
    need = len(home_games) // 2 + 1
    state = {(0, 0): 1.0}
    won = 0.0
    for at_home in home_games:
        p = game_probability(better, worse) if at_home == "H" else 1 - game_probability(worse, better)
        following = {}
        for (a, b), chance in state.items():
            for a2, b2, c in ((a + 1, b, chance * p), (a, b + 1, chance * (1 - p))):
                if a2 == need:
                    won += c
                elif b2 < need:
                    following[(a2, b2)] = following.get((a2, b2), 0.0) + c
        state = following
    return won


def play_bracket(seeds: list, talent: np.ndarray, draws) -> int:
    """One league's playoffs: seeds 3 v 6 and 4 v 5 in the first round,
    then 1 v the 4/5 winner and 2 v the 3/6 winner, then the pennant.
    Returns the champion."""
    def series(high, low, pattern):
        return high if next(draws) < series_probability(talent[seeds[high]], talent[seeds[low]], pattern) else low
    low_a, low_b = series(3, 4, "HHH"), series(2, 5, "HHH")
    final_a, final_b = series(0, low_a, "HHAAH"), series(1, low_b, "HHAAH")
    high, low = sorted((final_a, final_b))
    return seeds[series(high, low, "HHAAAHH")]


def simulate(talent: np.ndarray, pairs: pd.DataFrame, n_sims: int = None, seed: int = 0, talent_sd: float = None, playoffs: bool = True) -> dict:
    """`n_sims` seasons played and seeded. Arrays over [sims, team]:
    `wins`, `made`, `division`, `bye`, and with `playoffs` `pennant` and
    `champion`."""
    n_sims = config.MLB_PROJECTION_SIMS if n_sims is None else n_sims
    rng = np.random.default_rng(seed)
    wins, played, drawn = simulate_seasons(talent, pairs, n_sims, rng, talent_sd)
    games = played.sum(axis=1)
    total = wins.sum(axis=2)
    def ratio(top, bottom):
        return np.round(np.divide(top, bottom, out=np.zeros(top.shape), where=bottom > 0), 6)
    tables = {"rate": ratio(total, np.broadcast_to(games, total.shape)),
              "division": ratio((wins * SAME_DIVISION).sum(axis=2), np.broadcast_to((played * SAME_DIVISION).sum(axis=1), total.shape)),
              "league": ratio((wins * SAME_LEAGUE).sum(axis=2), np.broadcast_to((played * SAME_LEAGUE).sum(axis=1), total.shape))}
    n = len(TEAMS)
    seeds = np.zeros((n_sims, n), dtype=np.int8)
    pennant = np.zeros((n_sims, n), dtype=bool)
    champion = np.zeros((n_sims, n), dtype=bool)
    draws = iter(rng.random(n_sims * 11)) if playoffs else None
    for s in range(n_sims):
        table = Standings(wins[s], played, rng, {key: value[s] for key, value in tables.items()})
        winners = []
        for league in range(2):
            order = table.seed(league)
            for position, club in enumerate(order):
                seeds[s, club] = position + 1
            if playoffs:
                winners.append(play_bracket(order, drawn[s], draws))
        if playoffs:
            pennant[s, winners] = True
            al, nl = winners
            # Home field in the World Series goes to the better record.
            high, low = (al, nl) if (total[s, al], -al) >= (total[s, nl], -nl) else (nl, al)
            champion[s, high if next(draws) < series_probability(drawn[s, high], drawn[s, low], "HHAAAHH") else low] = True
    out = {"wins": total, "seed": seeds, "made": seeds > 0, "division": (seeds >= 1) & (seeds <= 3), "bye": (seeds >= 1) & (seeds <= 2)}
    if playoffs:
        out["pennant"], out["champion"] = pennant, champion
    return out


def team_table(sim: dict, talent: pd.Series, last: pd.DataFrame | None = None) -> list:
    """One row per team: its projection, the range most seasons land in,
    and its chances."""
    divisions = list(DIVISIONS)
    by_team = last.set_index("team") if last is not None else None
    rows = []
    for t, team in enumerate(TEAMS):
        wins = sim["wins"][:, t]
        row = {"team": team, "division": divisions[DIVISION_OF[t]], "league": LEAGUES[LEAGUE_OF[t]],
               "projected_wins": round(float(wins.mean()), 1), "wins_low": int(np.percentile(wins, 10)), "wins_high": int(np.percentile(wins, 90)),
               "talent": round(float(talent[team]), 4),
               "playoffs": round(float(sim["made"][:, t].mean()), 4), "division_title": round(float(sim["division"][:, t].mean()), 4),
               "bye": round(float(sim["bye"][:, t].mean()), 4)}
        if "champion" in sim:
            row["pennant"] = round(float(sim["pennant"][:, t].mean()), 4)
            row["world_series"] = round(float(sim["champion"][:, t].mean()), 4)
        if by_team is not None and team in by_team.index:
            row["last_wins"], row["last_losses"] = int(by_team.loc[team, "wins"]), int(by_team.loc[team, "losses"])
            row["last_run_wins"] = round(float(by_team.loc[team, "run_rate"]) * SEASON_GAMES, 1)
        rows.append(row)
    return rows


def build(lahman_dir: str, schedule: pd.DataFrame, n_sims: int = None, seed: int = 0) -> dict | None:
    """The page's data: projections for the season after the last complete
    one on hand. `schedule`: the site's team schedule file, which is both
    the latest season's results and the shape of the next. None when the
    schedule file's season is still being played."""
    seasons = all_seasons(lahman_dir, schedule)
    latest = schedule_season(schedule)
    if (latest["wins"] + latest["losses"]).min() < SEASON_GAMES - 3:
        return None
    last = int(max(seasons["season"].max(), latest["season"].iloc[0]))
    target = last + 1
    talent = project(seasons, target)
    sim = simulate(talent.to_numpy(), pairings(schedule), n_sims, seed)
    return {"season": target, "based_on": [target - 1, target - 2, target - 3], "sims": int(sim["made"].shape[0]),
            "playoff_teams": PLAYOFF_TEAMS, "teams": team_table(sim, talent, seasons[seasons["season"] == last])}
