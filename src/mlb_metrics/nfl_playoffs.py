"""NFL playoff odds: the rest of the regular season played out many times.

Why (2026-12-09, user request, from a design review's "what would you
add": "run those game-by-game chances through the rest of the regular
season ... each team gets its chance of winning the division, making the
playoffs and getting the top seed", and "measure how much each game this
week changes the playoff picture").

How it works:

* **Games.** Every game still to play gets a home win chance. This week's
  come from the site's own picks (the model that knows who is hurt);
  later weeks come from Elo ratings (nfl_team_strength.compute_elo_ratings,
  the same recipe the picks use as one input) plus home field.
* **Uncertainty.** A rating held fixed for the rest of the season makes
  the odds too sure (teams given 88% made it 82% of the time), so each
  simulated season starts every team some way off its rating
  (config.NFL_PLAYOFF_RATING_SD): in one it is better than it looks
  today, in another worse. A rating can also follow its simulated results
  game by game (config.NFL_PLAYOFF_SIM_K), the other common fix; tested
  on top of the first it did not help, so it is off.
  scripts/backtest_nfl_playoff_odds.py chose both on 24 seasons.
* **Seeding.** Each simulated season is seeded by the NFL's tiebreakers
  through strength of schedule - head-to-head, division record, common
  games, conference record, strength of victory, strength of schedule -
  for division ties and wild-card ties, with the league's rule that a
  tie among three or more starts over once a club drops out. The steps
  after strength of schedule (points rankings, net points, touchdowns)
  fall to a coin flip; they almost never decide a spot. The same code
  seeds every real season since 2002 exactly as the league did (the
  backtest script checks).
* **Stakes.** A game's stake for a team is its chance (of the playoffs,
  its division, the top seed, a top-five draft pick) in the simulated
  seasons where the home team won the game, less its chance where the
  visitors did. No second simulation: the seasons are split by how that
  game came out. The page turns these into each team's rooting guide
  (2026-12-09, user request: "a collapsed list of the teams ... that
  expands to see every team whose win would impact their odds", with
  "seeding implications, especially for teams who've already clinched,
  or draft pick odds").
* **Draft order.** The clubs that miss the playoffs pick first, worst
  record first, ties to the weaker schedule (the league's rule), then a
  coin. It is each club's own first-round slot: trades are not tracked,
  and the playoff clubs' slots (set by how far they go) are not given.
* **Playoffs.** The bracket is played out with the same ratings (higher
  seed at home, the Super Bowl on neutral ground) for each team's title
  chance.

Not an input to any pick.
"""

import numpy as np
import pandas as pd

from mlb_metrics import config
from mlb_metrics.nfl_player_value import DIVISIONS, TEAM_ALIASES

TEAMS = [team for teams in DIVISIONS.values() for team in teams]
INDEX = {team: i for i, team in enumerate(TEAMS)}
DIVISION_OF = np.array([d for d, teams in enumerate(DIVISIONS.values()) for _ in teams])
CONFERENCE_OF = DIVISION_OF // 4          # DIVISIONS lists the AFC's four, then the NFC's
SAME_DIVISION = (DIVISION_OF[:, None] == DIVISION_OF[None, :]).astype(float)
SAME_CONFERENCE = (CONFERENCE_OF[:, None] == CONFERENCE_OF[None, :]).astype(float)
CONFERENCES = ["AFC", "NFC"]


def load_schedules(raw_dir: str) -> pd.DataFrame:
    """Every season's schedule on disk: the pipeline's schedules_<season>
    files and, when it is there, the older-games file (1999-2015)."""
    import glob
    import os

    frames = []
    older = os.path.join(raw_dir, "past_games_1999_2015.csv")
    if os.path.exists(older):
        frames.append(pd.read_csv(older))
    frames += [pd.read_parquet(path) for path in sorted(glob.glob(os.path.join(raw_dir, "schedules_*.parquet")))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["season", "game_type", "week", "home_team", "away_team", "home_score", "away_score"])


def playoff_teams(season: int) -> int:
    """Clubs each conference sends: seven since 2020, six before."""
    return 7 if season >= 2020 else 6


def season_games(schedules: pd.DataFrame, season: int) -> pd.DataFrame:
    """The season's regular-season games in schedule order, with today's
    team codes: `home`, `away` (indexes into TEAMS), `home_win` (1, 0, 0.5
    for a tie, NaN when not played yet), `week`, `gameday`, `game_id`."""
    games = schedules[schedules["season"] == season]
    if "game_type" in games.columns:
        games = games[games["game_type"] == "REG"]
    games = games.sort_values([c for c in ("week", "gameday", "game_id") if c in games.columns]).reset_index(drop=True)
    home = games["home_team"].replace(TEAM_ALIASES).map(INDEX)
    away = games["away_team"].replace(TEAM_ALIASES).map(INDEX)
    margin = pd.to_numeric(games["home_score"], errors="coerce") - pd.to_numeric(games["away_score"], errors="coerce")
    out = pd.DataFrame({
        "game_id": games["game_id"], "week": games["week"].astype(int), "gameday": games.get("gameday", pd.Series("", index=games.index)),
        "home": home, "away": away,
        "home_win": np.where(margin.isna(), np.nan, np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, 0.5))),
    })
    return out.dropna(subset=["home", "away"]).astype({"home": int, "away": int}).reset_index(drop=True)


def win_probability(home_rating, away_rating, home_edge: float = None):
    """Elo's chance the home team wins, with `home_edge` points of home
    field (config.NFL_ELO_HOME_EDGE; 0 on neutral ground)."""
    edge = config.NFL_ELO_HOME_EDGE if home_edge is None else home_edge
    return 1.0 / (1.0 + 10.0 ** (-(home_rating + edge - away_rating) / 400.0))


def simulate_games(games: pd.DataFrame, ratings: np.ndarray, n_sims: int, rng: np.random.Generator,
                   known: dict | None = None, rating_sd: float = None, sim_k: float = None):
    """Plays out every unplayed game `n_sims` times, week by week.

    `ratings`: Elo by TEAMS index. `known`: {row index in `games`: home win
    chance} for games priced some better way (this week's picks). Each
    simulated season starts every team `rating_sd` Elo points (one standard
    deviation) off its rating and moves a team's rating `sim_k` x (result -
    expected) after each simulated game.

    Returns (`results` [sims, games]: 1 home win, 0 away, 0.5 a real tie;
    `final` [sims, teams]: each simulated season's closing ratings).
    """
    rating_sd = config.NFL_PLAYOFF_RATING_SD if rating_sd is None else rating_sd
    sim_k = config.NFL_PLAYOFF_SIM_K if sim_k is None else sim_k
    known = known or {}
    live = np.repeat(np.asarray(ratings, dtype=float)[None, :], n_sims, axis=0)
    if rating_sd:
        live = live + rng.normal(0.0, rating_sd, size=live.shape)
    results = np.empty((n_sims, len(games)), dtype=np.float32)
    for g, (home, away, played) in enumerate(zip(games["home"], games["away"], games["home_win"])):
        if not np.isnan(played):
            results[:, g] = played
            continue
        expected = win_probability(live[:, home], live[:, away])
        chance = np.full(n_sims, known[g]) if g in known else expected
        won = (rng.random(n_sims) < chance).astype(np.float32)
        results[:, g] = won
        if sim_k:
            shift = sim_k * (won - expected)
            live[:, home] += shift
            live[:, away] -= shift
    return results, live


def head_to_head_tables(games: pd.DataFrame, results: np.ndarray):
    """(`wins` [sims, team, team]: games team i won from team j, a tie a
    half; `played` [team, team]: games between them)."""
    n = len(TEAMS)
    wins = np.zeros((results.shape[0], n, n), dtype=np.float32)
    played = np.zeros((n, n))
    for g, (home, away) in enumerate(zip(games["home"], games["away"])):
        wins[:, home, away] += results[:, g]
        wins[:, away, home] += 1.0 - results[:, g]
        played[home, away] += 1
        played[away, home] += 1
    return wins, played


class Season:
    """One finished (real or simulated) season, ready to seed: everything
    the tiebreakers read, each a vector over TEAMS."""

    def __init__(self, wins: np.ndarray, played: np.ndarray, rng: np.random.Generator | None = None, tables: dict | None = None):
        self.wins, self.played, self.rng = wins, played, rng
        games = played.sum(axis=1)
        t = tables or {}
        self.total = t["total"] if "total" in t else wins.sum(axis=1)
        self.pct = np.round(self.total / np.maximum(games, 1), 6)
        self.division = t["division"] if "division" in t else _ratio((wins * SAME_DIVISION).sum(axis=1), (played * SAME_DIVISION).sum(axis=1))
        self.conference = t["conference"] if "conference" in t else _ratio((wins * SAME_CONFERENCE).sum(axis=1), (played * SAME_CONFERENCE).sum(axis=1))
        self.victory = t["victory"] if "victory" in t else _ratio(wins @ self.total, wins @ games)
        self.schedule = t["schedule"] if "schedule" in t else _ratio(played @ self.total, played @ games)

    # ---- the steps: each returns one value per club in `clubs`, or None when it does not apply ----

    def _head_to_head(self, clubs, sweep_only):
        sub_w = self.wins[np.ix_(clubs, clubs)]
        sub_g = self.played[np.ix_(clubs, clubs)]
        if sweep_only and len(clubs) > 2:
            # Among three or more wild-card clubs it counts only as a sweep:
            # one club beat every other, or lost to every other.
            off = ~np.eye(len(clubs), dtype=bool)
            met = (sub_g > 0) | ~off
            if not met.all():
                return None
            beat_all = ((sub_w >= sub_g) & (sub_g > 0) | ~off).all(axis=1)
            if beat_all.any():
                return beat_all.astype(float)
            lost_all = ((sub_w == 0) | ~off).all(axis=1)
            if lost_all.any():
                return (~lost_all).astype(float)
            return None
        games = sub_g.sum(axis=1)
        if (games == 0).any():
            return None                                     # two wild-card clubs that never met
        return np.round(sub_w.sum(axis=1) / games, 6)

    def _common(self, clubs, minimum):
        shared = (self.played[clubs] > 0).all(axis=0)
        shared[clubs] = False
        games = self.played[np.ix_(clubs, np.flatnonzero(shared))].sum(axis=1)
        if not shared.any() or (games < minimum).any():
            return None
        return np.round(self.wins[np.ix_(clubs, np.flatnonzero(shared))].sum(axis=1) / games, 6)

    def _steps(self, clubs, kind):
        if kind == "division":
            yield self._head_to_head(clubs, sweep_only=False)
            yield self.division[clubs]
            yield self._common(clubs, minimum=1)
            yield self.conference[clubs]
        else:
            yield self._head_to_head(clubs, sweep_only=True)
            yield self.conference[clubs]
            yield self._common(clubs, minimum=4)
        yield self.victory[clubs]
        yield self.schedule[clubs]

    def best(self, clubs, kind: str) -> int:
        """The club the tiebreakers put first among `clubs`, all level on
        record. `kind`: "division" (clubs of one division) or "conference"
        (a wild-card tie, or seeding division winners). When a step drops
        some clubs, the rest start again from the first step - the
        league's rule for ties among three or more."""
        clubs = list(clubs)
        while len(clubs) > 1:
            for values in self._steps(clubs, kind):
                if values is None:
                    continue
                top = values.max()
                keep = [club for club, value in zip(clubs, values) if value >= top - 1e-9]
                if len(keep) < len(clubs):
                    clubs = keep
                    break
            else:
                # Past strength of schedule: the league goes on to points
                # rankings and net points; here, a coin.
                return int(self.rng.choice(clubs)) if self.rng is not None else int(min(clubs))
        return int(clubs[0])

    def _leaders(self, clubs):
        top = max(self.pct[club] for club in clubs)
        return [club for club in clubs if self.pct[club] >= top - 1e-9]

    def seed(self, conference: int, n_teams: int) -> list:
        """The conference's playoff clubs in seed order: its four division
        winners by record, then the wild cards."""
        winners, others = [], []
        for division in range(conference * 4, conference * 4 + 4):
            members = list(np.flatnonzero(DIVISION_OF == division))
            winner = self.best(self._leaders(members), "division")
            winners.append(winner)
            others += [club for club in members if club != winner]
        seeds = []
        while winners:
            pick = self.best(self._leaders(winners), "conference")
            seeds.append(pick)
            winners.remove(pick)
        while len(seeds) < n_teams:
            tied = self._leaders(others)
            if len(tied) > 1:
                # Only the best of each division's tied clubs goes forward.
                by_division = {}
                for club in tied:
                    by_division.setdefault(DIVISION_OF[club], []).append(club)
                tied = [self.best(group, "division") for group in by_division.values()]
            pick = self.best(tied, "conference")
            seeds.append(pick)
            others.remove(pick)
        return seeds


def _ratio(top, bottom):
    return np.round(np.divide(top, bottom, out=np.zeros_like(np.asarray(top, dtype=float)), where=np.asarray(bottom) > 0), 6)


def season_tables(wins: np.ndarray, played: np.ndarray) -> dict:
    """The record tables Season reads, for every simulated season at once
    ([sims, team] each) - far quicker than one season at a time."""
    games = played.sum(axis=1)
    total = wins.sum(axis=2)
    def ratio(top, bottom):
        return np.round(np.divide(top, bottom, out=np.zeros(top.shape), where=bottom > 0), 6)
    return {
        "total": total,
        "division": ratio((wins * SAME_DIVISION).sum(axis=2), np.broadcast_to((played * SAME_DIVISION).sum(axis=1), total.shape)),
        "conference": ratio((wins * SAME_CONFERENCE).sum(axis=2), np.broadcast_to((played * SAME_CONFERENCE).sum(axis=1), total.shape)),
        "victory": ratio(np.einsum("sij,sj->si", wins, total), np.einsum("sij,j->si", wins, games)),
        "schedule": ratio(total @ played.T, np.broadcast_to(played @ games, total.shape)),
    }


def play_bracket(seeds: list, ratings: np.ndarray, draws) -> int:
    """One conference's playoffs: the top seed (the top two, with six
    clubs) sits out the first round, every round pairs the best seed left
    with the worst, the better seed is at home. Returns the champion.
    `draws`: an iterator of uniform random numbers."""
    alive = list(range(len(seeds)))                       # seed positions still in it
    byes = 1 if len(seeds) == 7 else 2
    first = True
    while len(alive) > 1:
        waiting = alive[:byes] if first else []
        playing = alive[byes:] if first else alive
        winners = []
        for k in range(len(playing) // 2):
            high, low = playing[k], playing[-1 - k]
            chance = win_probability(ratings[seeds[high]], ratings[seeds[low]])
            winners.append(high if next(draws) < chance else low)
        alive = sorted(waiting + winners)
        first = False
    return seeds[alive[0]]


def simulate(games: pd.DataFrame, ratings: np.ndarray, season: int, n_sims: int = None, seed: int = 0,
             known: dict | None = None, rating_sd: float = None, sim_k: float = None, playoffs: bool = True) -> dict:
    """The whole thing: `n_sims` seasons played out and seeded.

    Returns arrays over [sims, team] - `made` (in the playoffs), `division`
    (won it), `top_seed`, `seed` (1-7, 0 when out), `wins`, and with
    `playoffs` `conference_champion` and `champion` - plus `results`
    [sims, games]."""
    n_sims = config.NFL_PLAYOFF_SIMS if n_sims is None else n_sims
    rng = np.random.default_rng(seed)
    results, final = simulate_games(games, ratings, n_sims, rng, known, rating_sd, sim_k)
    wins, played = head_to_head_tables(games, results)
    tables = season_tables(wins, played)
    n_teams, n = playoff_teams(season), len(TEAMS)
    seeds = np.zeros((n_sims, n), dtype=np.int8)
    division = np.zeros((n_sims, n), dtype=bool)
    conference_champion = np.zeros((n_sims, n), dtype=bool)
    champion = np.zeros((n_sims, n), dtype=bool)
    draws = iter(rng.random(n_sims * 16)) if playoffs else None
    for s in range(n_sims):
        table = Season(wins[s], played, rng, {key: value[s] for key, value in tables.items()})
        winners = []
        for conference in range(2):
            order = table.seed(conference, n_teams)
            for position, club in enumerate(order):
                seeds[s, club] = position + 1
            division[s, order[:4]] = True
            if playoffs:
                winners.append(play_bracket(order, final[s], draws))
        if playoffs:
            conference_champion[s, winners] = True
            afc, nfc = winners
            champion[s, afc if next(draws) < win_probability(final[s, afc], final[s, nfc], home_edge=0.0) else nfc] = True
    out = {"results": results, "seed": seeds, "made": seeds > 0, "division": division, "top_seed": seeds == 1,
           "wins": tables["total"], "pick": draft_picks(tables, played, seeds > 0, rng)}
    if playoffs:
        out["conference_champion"], out["champion"] = conference_champion, champion
    return out


def draft_picks(tables: dict, played: np.ndarray, made: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each simulated season's draft slot for the clubs out of the
    playoffs ([sims, team]; 0 for a playoff club): worst record first,
    ties to the weaker schedule, then a coin."""
    games = played.sum(axis=1)
    rate = tables["total"] / np.maximum(games, 1)
    key = np.round(rate, 6) * 1000.0 + tables["schedule"] + rng.random(rate.shape) * 1e-7
    key = np.where(made, np.inf, key)
    order = np.argsort(key, axis=1)
    picks = np.empty_like(order)
    np.put_along_axis(picks, order, np.arange(1, key.shape[1] + 1)[None, :], axis=1)
    return np.where(made, 0, picks).astype(np.int8)


# What a game can move for a team: the page's name for it and the seasons it happened in.
STAKES = {
    "playoffs": lambda sim: sim["made"],
    "division": lambda sim: sim["division"],
    "top_seed": lambda sim: sim["top_seed"],
    "top5": lambda sim: (sim["pick"] >= 1) & (sim["pick"] <= 5),
}


def stakes(sim: dict, games: pd.DataFrame, game_rows: list, minimum: float = 0.005) -> list:
    """For each game in `game_rows` (row indexes of `games`, not yet
    played): for every team and each thing in STAKES, its chance in the
    seasons the home team won the game and in those the visitors did -
    `[with a home win, with an away win]` - kept where the two differ by
    at least `minimum`. A game's `swing` is the playoff moves of all teams
    added up. Biggest swing first."""
    out = []
    happened = {name: pick(sim) for name, pick in STAKES.items()}
    for g in game_rows:
        home_won = sim["results"][:, g] > 0.5
        if home_won.all() or not home_won.any():
            continue
        home, away = int(games["home"].iloc[g]), int(games["away"].iloc[g])
        rows = {}
        swing = 0.0
        for name, seasons in happened.items():
            with_home, with_away = seasons[home_won].mean(axis=0), seasons[~home_won].mean(axis=0)
            move = with_home - with_away
            if name == "playoffs":
                swing = float(np.abs(move).sum())
            for t in np.flatnonzero((np.abs(move) >= minimum) | (name == "playoffs") & np.isin(np.arange(len(TEAMS)), (home, away))):
                rows.setdefault(int(t), {"team": TEAMS[t]})[name] = [round(float(with_home[t]), 4), round(float(with_away[t]), 4)]
        teams = sorted(rows.values(), key=lambda row: -abs(row.get("playoffs", [0, 0])[0] - row.get("playoffs", [0, 0])[1]))
        out.append({"game_id": games["game_id"].iloc[g], "gameday": str(games["gameday"].iloc[g]), "home": TEAMS[home], "away": TEAMS[away],
                    "home_win_probability": round(float(home_won.mean()), 4), "swing": round(swing, 4), "teams": teams})
    return sorted(out, key=lambda row: -row["swing"])


def team_table(sim: dict, games: pd.DataFrame) -> list:
    """One row per team: its record so far and its chances."""
    played = games.dropna(subset=["home_win"])
    won = np.zeros(len(TEAMS))
    lost = np.zeros(len(TEAMS))
    tied = np.zeros(len(TEAMS))
    for home, away, result in zip(played["home"], played["away"], played["home_win"]):
        if result == 0.5:
            tied[[home, away]] += 1
        else:
            won[home if result == 1 else away] += 1
            lost[away if result == 1 else home] += 1
    divisions = list(DIVISIONS)
    rows = []
    for t, team in enumerate(TEAMS):
        row = {"team": team, "division": divisions[DIVISION_OF[t]], "conference": CONFERENCES[CONFERENCE_OF[t]],
               "wins": int(won[t]), "losses": int(lost[t]), "ties": int(tied[t]),
               "projected_wins": round(float(sim["wins"][:, t].mean()), 1),
               "playoffs": round(float(sim["made"][:, t].mean()), 4), "division_title": round(float(sim["division"][:, t].mean()), 4),
               "top_seed": round(float(sim["top_seed"][:, t].mean()), 4),
               # Its chance of each seed (first to last), and of a draft slot when it misses.
               "seeds": [round(float((sim["seed"][:, t] == k).mean()), 4) for k in range(1, int(sim["seed"].max()) + 1)],
               "first_pick": round(float((sim["pick"][:, t] == 1).mean()), 4),
               "top5_pick": round(float(((sim["pick"][:, t] >= 1) & (sim["pick"][:, t] <= 5)).mean()), 4),
               "projected_pick": round(float(sim["pick"][:, t][sim["pick"][:, t] > 0].mean()), 1) if (sim["pick"][:, t] > 0).mean() >= 0.05 else None}
        if "champion" in sim:
            row["conference_title"] = round(float(sim["conference_champion"][:, t].mean()), 4)
            row["super_bowl"] = round(float(sim["champion"][:, t].mean()), 4)
        rows.append(row)
    return rows


def build(schedules: pd.DataFrame, season: int, picks: pd.DataFrame | None = None, n_sims: int = None, seed: int = 0) -> dict | None:
    """The page's data for `season`: every team's chances and this week's
    games by what is at stake. `schedules`: every season on file (Elo's
    memory); `picks`: the site's game picks (game_id, home_team,
    predicted_winner, predicted_probability) - the unplayed ones price
    this week's games. None when the season has no games on file."""
    from mlb_metrics import nfl_team_strength

    games = season_games(schedules, season)
    if games.empty:
        return None
    elo = nfl_team_strength.compute_elo_ratings(schedules[schedules["season"] <= season], current_season=season)
    ratings = np.array([elo.get(team, config.NFL_ELO_START) for team in TEAMS])
    left = games[games["home_win"].isna()]
    week = int(left["week"].min()) if len(left) else None
    known = {}
    if picks is not None and len(left):
        by_game = {row.game_id: row for row in picks.itertuples()}
        for g in left.index:
            pick = by_game.get(games["game_id"].iloc[g])
            chance = pd.to_numeric(getattr(pick, "predicted_probability", None), errors="coerce") if pick is not None else np.nan
            if pick is not None and not np.isnan(chance):
                home = TEAM_ALIASES.get(pick.home_team, pick.home_team)
                winner = TEAM_ALIASES.get(pick.predicted_winner, pick.predicted_winner)
                known[g] = float(chance if winner == home else 1.0 - chance)
    sim = simulate(games, ratings, season, n_sims, seed, known)
    this_week = [g for g in left.index if games["week"].iloc[g] == week] if week is not None else []
    return {
        "season": int(season), "week": week, "sims": int(sim["made"].shape[0]), "playoff_teams": playoff_teams(season),
        "games_left": int(len(left)), "priced_by_picks": len(known),
        "teams": team_table(sim, games), "games": stakes(sim, games, this_week),
    }
