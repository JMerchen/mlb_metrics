"""Tests for src/mlb_metrics/mlb_projections.py: next season's wins from
past seasons, the simulated season, its seeding and its playoffs.
(scripts/backtest_mlb_projections.py holds the test against real
seasons.)"""

import numpy as np
import pandas as pd
import pytest

from mlb_metrics import config, mlb_projections as mp

T = mp.INDEX


def _schedule(season=2026, per_pair=3, played=1.0, seed=2):
    """Every team hosts every other `per_pair` times (174 games each); one
    row per team-game, as the site's schedule file has them."""
    rng = np.random.default_rng(seed)
    strength = dict(zip(mp.TEAMS, np.linspace(0.62, 0.38, 30)))
    rows = []
    for home in mp.TEAMS:
        for away in mp.TEAMS:
            if home == away:
                continue
            for k in range(per_pair):
                done = rng.random() < played
                home_runs = rng.poisson(4.5 * strength[home] / 0.5) if done else np.nan
                away_runs = rng.poisson(4.5 * strength[away] / 0.5) if done else np.nan
                if done and home_runs == away_runs:
                    home_runs += 1
                for team, opponent, at_home, scored, allowed in ((home, away, 1, home_runs, away_runs), (away, home, 0, away_runs, home_runs)):
                    rows.append({"team": team, "date": f"{season}-06-01", "opponent": opponent, "home": at_home, "runs_for": scored,
                                 "runs_against": allowed, "result": ("W" if scored > allowed else "L") if done else None})
    return pd.DataFrame(rows)


def _history(tmp_path, seasons):
    """History tables with one pitcher and one batter line a team-season."""
    pitching, batting = [], []
    for season, team, wins, losses, scored, allowed in seasons:
        pitching.append({"yearID": season, "teamID": team, "W": wins, "L": losses, "R": allowed})
        batting.append({"yearID": season, "teamID": team, "R": scored})
    pd.DataFrame(pitching).to_parquet(tmp_path / "pitching.parquet")
    pd.DataFrame(batting).to_parquet(tmp_path / "batting.parquet")
    return str(tmp_path)


def test_the_league_is_two_leagues_of_three_divisions():
    assert len(mp.TEAMS) == 30 and mp.LEAGUES == ["AL", "NL"]
    assert mp.LEAGUE_OF[T["NYY"]] == 0 and mp.LEAGUE_OF[T["LAD"]] == 1
    assert mp.DIVISION_OF[T["NYY"]] == mp.DIVISION_OF[T["BOS"]] != mp.DIVISION_OF[T["DET"]]
    assert (mp.SAME_DIVISION.sum(axis=1) == 5).all() and (mp.SAME_LEAGUE.sum(axis=1) == 15).all()


def test_history_is_read_under_todays_team_codes_and_through_runs(tmp_path):
    lahman = _history(tmp_path, [(2024, "NYA", 94, 68, 815, 668), (2024, "OAK", 69, 93, 643, 764), (2025, "ATH", 76, 86, 733, 817)])
    seasons = mp.all_seasons(lahman)
    assert set(seasons["team"]) == {"NYY", "ATH"}
    yankees = seasons[seasons["team"] == "NYY"].iloc[0]
    assert yankees["win_rate"] == pytest.approx(94 / 162)
    assert yankees["run_rate"] == pytest.approx(815 ** 1.83 / (815 ** 1.83 + 668 ** 1.83))
    assert mp.pythagorean(700, 700) == pytest.approx(0.5)


def test_the_schedule_file_adds_a_season_the_history_does_not_have_once_it_is_complete(tmp_path):
    lahman = _history(tmp_path, [(2025, "NYA", 94, 68, 815, 668)])
    full = _schedule(2026)
    assert mp.all_seasons(lahman, full)["season"].max() == 2026
    part = _schedule(2026, played=0.5)
    assert mp.all_seasons(lahman, part)["season"].max() == 2025
    one = mp.schedule_season(full).set_index("team")
    assert (one["wins"] + one["losses"] == 174).all() and one["wins"].sum() == one["losses"].sum()


def test_a_projection_is_500_plus_a_share_of_each_past_seasons_gap(tmp_path):
    seasons = pd.DataFrame({"season": [2024, 2025, 2026, 2026], "team": ["NYY", "NYY", "NYY", "COL"], "run_rate": [0.56, 0.60, 0.58, 0.40]})
    inputs = mp.projection_inputs(seasons, 2027)
    assert inputs.loc["NYY"].round(3).tolist() == [0.08, 0.10, 0.06]
    assert inputs.loc["COL"].round(3).tolist() == [-0.10, 0.0, 0.0]            # a season it has no line for counts as average
    projected = mp.project(seasons, 2027, weights=(0.5, 0.2, 0.1))
    assert projected["NYY"] == pytest.approx(0.5 + 0.08 * 0.5 + 0.10 * 0.2 + 0.06 * 0.1)
    assert projected["BOS"] == pytest.approx(0.5)
    assert abs(mp.project(seasons, 2027)["NYY"] - 0.5) < 0.08                   # every team is pulled toward the middle


def test_one_game_log5_with_home_field():
    assert mp.game_probability(0.5, 0.5) == pytest.approx(config.MLB_HOME_WIN_RATE)
    assert mp.game_probability(0.5, 0.5, home_rate=0.5) == pytest.approx(0.5)
    # A .600 team against a .400 team on neutral ground: 0.6 * 0.6 / (0.6 * 0.6 + 0.4 * 0.4).
    assert mp.game_probability(0.6, 0.4, home_rate=0.5) == pytest.approx(0.36 / 0.52)
    assert mp.game_probability(0.6, 0.4) + mp.game_probability(0.4, 0.6, home_rate=1 - config.MLB_HOME_WIN_RATE) == pytest.approx(1.0)


def test_a_series_favors_the_better_team_more_the_longer_it_is():
    even = mp.series_probability(0.5, 0.5, "HHAAAHH")
    assert 0.5 < even < 0.53                                                    # home field alone
    assert mp.series_probability(0.5, 0.5, "HHH") > even                        # all three at home is worth more
    three, five, seven = (mp.series_probability(0.6, 0.45, pattern) for pattern in ("HHH", "HHAAH", "HHAAAHH"))
    assert 0.6 < five < seven and three > 0.6
    assert mp.series_probability(0.45, 0.6, "HHAAAHH") == pytest.approx(1 - mp.series_probability(0.6, 0.45, "AAHHHAA"))


def test_the_schedules_shape_is_every_pairing_and_its_games():
    pairs = mp.pairings(_schedule())
    assert len(pairs) == 30 * 29 and (pairs["games"] == 3).all()


def _standings(results):
    n = len(mp.TEAMS)
    wins, played = np.zeros((n, n)), np.zeros((n, n))
    for winner, loser in results:
        wins[T[winner], T[loser]] += 1
        played[T[winner], T[loser]] += 1
        played[T[loser], T[winner]] += 1
    games = np.maximum(played.sum(axis=1), 1)
    ratio = lambda top, bottom: np.round(np.divide(top, bottom, out=np.zeros(n), where=bottom > 0), 6)
    tables = {"rate": wins.sum(axis=1) / games, "division": ratio((wins * mp.SAME_DIVISION).sum(axis=1), (played * mp.SAME_DIVISION).sum(axis=1)),
              "league": ratio((wins * mp.SAME_LEAGUE).sum(axis=1), (played * mp.SAME_LEAGUE).sum(axis=1))}
    return mp.Standings(wins, played, np.random.default_rng(0), tables)


def test_ties_go_to_head_to_head_then_division_record_then_league_record():
    # New York and Boston both 2-2; New York won two of their three.
    table = _standings([("NYY", "BOS"), ("NYY", "BOS"), ("BOS", "NYY"), ("LAD", "NYY"), ("BOS", "LAD")])
    assert mp.TEAMS[table.best([T["NYY"], T["BOS"]])] == "NYY"
    # They split; Boston's other win is in the division.
    table = _standings([("NYY", "BOS"), ("BOS", "NYY"), ("BOS", "TOR"), ("TB", "NYY"), ("NYY", "LAD"), ("SD", "BOS")])
    assert table.rate[T["NYY"]] == table.rate[T["BOS"]]
    assert mp.TEAMS[table.best([T["NYY"], T["BOS"]])] == "BOS"
    # Wild-card clubs from two divisions that never met, each 1-1: Detroit's win came in the league.
    table = _standings([("DET", "SEA"), ("LAD", "DET"), ("HOU", "SD"), ("TEX", "HOU")])
    assert mp.TEAMS[table.best([T["DET"], T["HOU"]])] == "DET"


def test_every_simulated_season_fills_both_fields_and_crowns_one_champion():
    pairs = mp.pairings(_schedule())
    talent = np.linspace(0.58, 0.42, 30)
    sim = mp.simulate(talent, pairs, n_sims=300, seed=1)
    assert (sim["made"].sum(axis=1) == 12).all() and (sim["division"].sum(axis=1) == 6).all()
    assert (sim["bye"].sum(axis=1) == 4).all() and (sim["pennant"].sum(axis=1) == 2).all() and (sim["champion"].sum(axis=1) == 1).all()
    assert (sim["champion"] <= sim["pennant"]).all() and (sim["pennant"] <= sim["made"]).all() and (sim["bye"] <= sim["division"]).all()
    assert sim["wins"].sum(axis=1) == pytest.approx(np.full(300, 30 * 174 / 2))
    # In each league a pennant winner; better teams win more.
    assert (sim["pennant"][:, mp.LEAGUE_OF == 0].sum(axis=1) == 1).all()
    assert sim["wins"][:, 0].mean() > sim["wins"][:, 29].mean() + 15


def test_talent_that_can_turn_out_either_way_widens_the_range_of_seasons():
    pairs = mp.pairings(_schedule())
    talent = np.full(30, 0.5)
    fixed = mp.simulate(talent, pairs, n_sims=400, seed=3, talent_sd=0.0, playoffs=False)
    unsure = mp.simulate(talent, pairs, n_sims=400, seed=3, talent_sd=0.05, playoffs=False)
    assert unsure["wins"].std(axis=0).mean() > 1.3 * fixed["wins"].std(axis=0).mean()
    assert fixed["wins"].std(axis=0).mean() == pytest.approx(np.sqrt(174 * 0.25), rel=0.15)   # the luck of the games alone


def test_build_projects_the_season_after_a_complete_one_and_waits_through_an_unfinished_one(tmp_path):
    lahman = _history(tmp_path, [(2025, "NYA", 94, 68, 815, 668), (2025, "COL", 60, 102, 600, 900)])
    data = mp.build(lahman, _schedule(2026), n_sims=300, seed=5)
    assert data["season"] == 2027 and data["based_on"] == [2026, 2025, 2024] and data["playoff_teams"] == 6
    assert len(data["teams"]) == 30
    assert sum(t["playoffs"] for t in data["teams"]) == pytest.approx(12, abs=0.01)
    assert sum(t["world_series"] for t in data["teams"]) == pytest.approx(1, abs=0.01)
    by_team = {t["team"]: t for t in data["teams"]}
    best, worst = by_team[mp.TEAMS[0]], by_team[mp.TEAMS[29]]                    # the fixture's strongest and weakest
    assert best["projected_wins"] > worst["projected_wins"] and best["playoffs"] > worst["playoffs"]
    assert best["wins_low"] < best["projected_wins"] < best["wins_high"]
    assert best["last_wins"] + best["last_losses"] == 174
    assert 0.38 < worst["talent"] < 0.5 < best["talent"] < 0.62                  # pulled toward the middle
    assert mp.build(lahman, _schedule(2027, played=0.4), n_sims=50) is None
