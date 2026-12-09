"""Tests for src/mlb_metrics/nfl_playoffs.py: the tiebreakers, the
simulated seasons, and what a game is worth to the playoff race. (The
script scripts/backtest_nfl_playoff_odds.py checks the seeding against
every real season since 2002; these are the rules one at a time.)"""

import numpy as np
import pandas as pd
import pytest

from mlb_metrics import nfl_playoffs as po

T = po.INDEX


def _table(results):
    """A Season from (winner, loser) pairs."""
    n = len(po.TEAMS)
    wins, played = np.zeros((n, n)), np.zeros((n, n))
    for winner, loser in results:
        wins[T[winner], T[loser]] += 1
        played[T[winner], T[loser]] += 1
        played[T[loser], T[winner]] += 1
    return po.Season(wins, played, np.random.default_rng(0))


def _schedule(weeks=6, played_weeks=4, season=2026, seed=3):
    """Every team plays once a week (the circle method), the home team
    winning 60% of the games already played."""
    rng = np.random.default_rng(seed)
    order = list(po.TEAMS)
    rows = []
    for week in range(1, weeks + 1):
        for k in range(16):
            home, away = order[k], order[31 - k]
            done = week <= played_weeks
            home_won = rng.random() < 0.6
            rows.append({"game_id": f"{season}_{week:02d}_{away}_{home}", "season": season, "game_type": "REG", "week": week,
                         "gameday": f"2026-10-{week:02d}", "home_team": home, "away_team": away,
                         "home_score": (24 if home_won else 17) if done else np.nan, "away_score": (17 if home_won else 24) if done else np.nan})
        order = [order[0]] + [order[-1]] + order[1:-1]
    return pd.DataFrame(rows)


def test_the_league_is_laid_out_as_two_conferences_of_four_divisions():
    assert len(po.TEAMS) == 32 and po.CONFERENCES == ["AFC", "NFC"]
    assert po.CONFERENCE_OF[T["BUF"]] == 0 and po.CONFERENCE_OF[T["DAL"]] == 1
    assert po.DIVISION_OF[T["BUF"]] == po.DIVISION_OF[T["MIA"]] != po.DIVISION_OF[T["BAL"]]
    assert po.playoff_teams(2019) == 6 and po.playoff_teams(2020) == 7


def test_games_use_todays_team_codes_and_say_who_won():
    schedules = pd.DataFrame({
        "game_id": ["a", "b", "c", "d"], "season": 2015, "game_type": ["REG", "REG", "REG", "WC"], "week": [1, 1, 2, 19],
        "gameday": ["2015-09-13"] * 4, "home_team": ["OAK", "STL", "SD", "KC"], "away_team": ["KC", "SEA", "DEN", "OAK"],
        "home_score": [20, 20, np.nan, 30], "away_score": [27, 20, np.nan, 0],
    })
    games = po.season_games(schedules, 2015)
    assert len(games) == 3                                                    # the playoff game is left out
    assert [po.TEAMS[t] for t in games["home"]] == ["LV", "LA", "LAC"]
    assert games["home_win"].iloc[0] == 0.0 and games["home_win"].iloc[1] == 0.5 and np.isnan(games["home_win"].iloc[2])


def test_a_division_tie_goes_to_head_to_head_then_division_record():
    # Buffalo and Miami both 2-2; Buffalo beat Miami twice.
    table = _table([("BUF", "MIA"), ("BUF", "MIA"), ("DAL", "BUF"), ("NYG", "BUF"), ("MIA", "PHI"), ("MIA", "WAS")])
    assert table.pct[T["BUF"]] == table.pct[T["MIA"]]
    assert po.TEAMS[table.best([T["BUF"], T["MIA"]], "division")] == "BUF"
    # They split; Miami's other win is in the division, Buffalo's outside it.
    table = _table([("BUF", "MIA"), ("MIA", "BUF"), ("MIA", "NE"), ("NYJ", "BUF"), ("BUF", "DAL"), ("PHI", "MIA")])
    assert table.pct[T["BUF"]] == table.pct[T["MIA"]]
    assert table.division[T["MIA"]] > table.division[T["BUF"]]
    assert po.TEAMS[table.best([T["BUF"], T["MIA"]], "division")] == "MIA"


def test_a_wild_card_tie_between_two_clubs_goes_to_head_to_head_only_if_they_met_then_conference_record():
    # Baltimore beat Kansas City; both 1-1.
    table = _table([("BAL", "KC"), ("DAL", "BAL"), ("KC", "NYG")])
    assert po.TEAMS[table.best([T["BAL"], T["KC"]], "conference")] == "BAL"
    # They never met: Kansas City's win is in the conference, Baltimore's is not.
    table = _table([("BAL", "DAL"), ("HOU", "BAL"), ("KC", "HOU"), ("NYG", "KC")])
    assert table._head_to_head([T["BAL"], T["KC"]], sweep_only=True) is None
    assert po.TEAMS[table.best([T["BAL"], T["KC"]], "conference")] == "KC"


def test_among_three_wild_card_clubs_head_to_head_counts_only_as_a_sweep():
    clubs = [T["BAL"], T["KC"], T["HOU"]]
    # Baltimore beat both others: a sweep, so Baltimore.
    swept = _table([("BAL", "KC"), ("BAL", "HOU"), ("KC", "HOU"), ("DAL", "BAL"), ("DAL", "BAL"), ("HOU", "NYG"), ("HOU", "PHI"),
                    ("KC", "NYG"), ("PHI", "KC")])
    assert len({swept.pct[c] for c in clubs}) == 1
    assert po.TEAMS[swept.best(clubs, "conference")] == "BAL"
    # A circle (each beat one, lost to one): no sweep, so it does not apply.
    circle = _table([("BAL", "KC"), ("KC", "HOU"), ("HOU", "BAL")])
    assert circle._head_to_head(clubs, sweep_only=True) is None
    # One club lost to both others: it drops out and the other two start over (Kansas City beat Houston).
    table = _table([("KC", "BAL"), ("HOU", "BAL"), ("KC", "HOU"), ("BAL", "DAL"), ("BAL", "NYG"), ("DAL", "KC"), ("NYG", "KC"),
                    ("HOU", "PHI"), ("WAS", "HOU")])
    assert len({table.pct[c] for c in clubs}) == 1
    assert po.TEAMS[table.best(clubs, "conference")] == "KC"


def test_when_a_step_drops_a_club_the_rest_start_again_from_the_top():
    # Three AFC East clubs level at 3-3. Head to head among them: Buffalo 3-1, Miami 2-2, New England 1-3.
    table = _table([("BUF", "MIA"), ("BUF", "MIA"), ("BUF", "NE"), ("NE", "BUF"), ("MIA", "NE"), ("MIA", "NE"),
                    ("DAL", "BUF"), ("NYG", "BUF"), ("MIA", "DAL"), ("PHI", "MIA"), ("NE", "DAL"), ("NE", "NYG")])
    clubs = [T["BUF"], T["MIA"], T["NE"]]
    assert len({table.pct[c] for c in clubs}) == 1
    assert po.TEAMS[table.best(clubs, "division")] == "BUF"
    # Without Buffalo, Miami swept New England.
    assert po.TEAMS[table.best([T["MIA"], T["NE"]], "division")] == "MIA"


def test_strength_of_victory_and_schedule_are_the_last_steps_before_the_coin():
    # Denver and Cleveland never met, each 1-1 with one conference win and one conference loss, no common opponent;
    # Denver's win came over a team that won another game.
    table = _table([("DEN", "HOU"), ("HOU", "DAL"), ("IND", "DEN"), ("CLE", "TEN"), ("JAX", "CLE"), ("NYG", "TEN")])
    assert table.conference[T["DEN"]] == table.conference[T["CLE"]]
    assert table.victory[T["DEN"]] > table.victory[T["CLE"]]
    assert po.TEAMS[table.best([T["DEN"], T["CLE"]], "conference")] == "DEN"


def test_a_conference_is_seeded_division_winners_first_then_wild_cards():
    schedule = _schedule(weeks=6, played_weeks=6)
    games = po.season_games(schedule, 2026)
    wins, played = po.head_to_head_tables(games, games["home_win"].to_numpy(dtype=np.float32)[None, :])
    table = po.Season(wins[0], played, np.random.default_rng(1))
    for conference in range(2):
        order = table.seed(conference, 7)
        assert len(set(order)) == 7 and all(po.CONFERENCE_OF[c] == conference for c in order)
        assert len({po.DIVISION_OF[c] for c in order[:4]}) == 4                 # one winner from each division
        for winner in order[:4]:                                               # nobody in its division has a better record
            assert table.pct[winner] == max(table.pct[po.DIVISION_OF == po.DIVISION_OF[winner]])
        assert list(table.pct[order[:4]]) == sorted(table.pct[order[:4]], reverse=True)
        assert list(table.pct[order[4:]]) == sorted(table.pct[order[4:]], reverse=True)
        left_out = [c for c in np.flatnonzero(po.CONFERENCE_OF == conference) if c not in order]
        assert max(table.pct[left_out]) <= table.pct[order[-1]]


def test_the_bracket_gives_the_top_seed_a_week_off_and_a_far_better_team_wins():
    ratings = np.full(32, 1500.0)
    seeds = [T[t] for t in ("BUF", "KC", "BAL", "HOU", "MIA", "DEN", "PIT")]
    ratings[T["PIT"]] = 3000.0                                                 # the seventh seed cannot lose
    assert po.TEAMS[po.play_bracket(seeds, ratings, iter(np.full(16, 0.5)))] == "PIT"
    # Evenly matched and every draw going the home team's way: the top seed, in two games (seven clubs) or two (six).
    draws = iter(np.zeros(16))
    assert po.TEAMS[po.play_bracket(seeds, np.full(32, 1500.0), draws)] == "BUF"
    assert len(list(draws)) == 16 - 6                                          # 3 + 2 + 1 games
    assert po.TEAMS[po.play_bracket(seeds[:6], np.full(32, 1500.0), iter(np.zeros(16)))] == "BUF"


def test_every_simulated_season_fills_the_field_and_crowns_one_champion():
    games = po.season_games(_schedule(), 2026)
    sim = po.simulate(games, np.full(32, 1500.0), 2026, n_sims=300, seed=5)
    assert (sim["made"].sum(axis=1) == 14).all() and (sim["division"].sum(axis=1) == 8).all()
    assert (sim["top_seed"].sum(axis=1) == 2).all() and (sim["champion"].sum(axis=1) == 1).all()
    assert (sim["conference_champion"].sum(axis=1) == 2).all()
    assert (sim["champion"] <= sim["conference_champion"]).all() and (sim["conference_champion"] <= sim["made"]).all()
    # Games already played come out the same in every season; the rest do not.
    played = games["home_win"].notna().to_numpy()
    assert (sim["results"][:, played] == games["home_win"].to_numpy(dtype=np.float32)[played]).all()
    assert 0.2 < sim["results"][:, ~played].mean() < 0.8


def test_letting_ratings_move_makes_the_odds_less_sure():
    games = po.season_games(_schedule(weeks=17, played_weeks=4), 2026)
    ratings = np.linspace(1350, 1650, 32)
    fixed = po.simulate(games, ratings, 2026, n_sims=600, seed=1, rating_sd=0, sim_k=0, playoffs=False)
    moving = po.simulate(games, ratings, 2026, n_sims=600, seed=1, rating_sd=120, sim_k=45, playoffs=False)
    sure = lambda sim: np.abs(sim["made"].mean(axis=0) - 0.5).mean()
    assert sure(moving) < sure(fixed)
    assert moving["wins"].std(axis=0).mean() > fixed["wins"].std(axis=0).mean()


def test_a_games_stakes_are_each_teams_chance_either_way_and_a_settled_game_has_none():
    games = po.season_games(_schedule(), 2026)
    left = list(games.index[games["home_win"].isna()])
    first = left[0]
    sim = po.simulate(games, np.full(32, 1500.0), 2026, n_sims=800, seed=2, playoffs=False)
    rows = po.stakes(sim, games, left[:16])
    assert [row["swing"] for row in rows] == sorted((row["swing"] for row in rows), reverse=True)
    row = next(r for r in rows if r["game_id"] == games["game_id"].iloc[first])
    home = next(t for t in row["teams"] if t["team"] == row["home"])
    away = next(t for t in row["teams"] if t["team"] == row["away"])
    # Each stake is [chance with a home win, chance with an away win].
    assert home["playoffs"][0] > home["playoffs"][1] and away["playoffs"][1] > away["playoffs"][0]
    home_won = sim["results"][:, first] > 0.5
    assert home["playoffs"][0] == pytest.approx(sim["made"][home_won][:, T[row["home"]]].mean(), abs=1e-4)
    # A stake is listed only where the game moves it; the playoff move of the two teams playing always is.
    for team in row["teams"]:
        for name in set(team) - {"team"}:
            assert name in po.STAKES and (abs(team[name][0] - team[name][1]) >= 0.005 or team["team"] in (row["home"], row["away"]))
    assert row["swing"] == pytest.approx(np.abs(sim["made"][home_won].mean(axis=0) - sim["made"][~home_won].mean(axis=0)).sum(), abs=1e-3)
    # A game whose result is certain in every season splits nothing.
    sure = po.simulate(games, np.full(32, 1500.0), 2026, n_sims=100, seed=2, known={first: 1.0}, playoffs=False)
    assert all(r["game_id"] != games["game_id"].iloc[first] for r in po.stakes(sure, games, [first]))


def test_build_prices_this_week_with_the_sites_picks_and_reports_every_team():
    schedule = _schedule()
    next_week = schedule[schedule["week"] == 5]
    game = next_week.iloc[0]
    picks = pd.DataFrame([{"game_id": game["game_id"], "home_team": game["home_team"], "predicted_winner": game["away_team"], "predicted_probability": 0.9}])
    data = po.build(schedule, 2026, picks, n_sims=400, seed=4)
    assert data["week"] == 5 and data["games_left"] == 32 and data["priced_by_picks"] == 1 and data["playoff_teams"] == 7
    assert len(data["teams"]) == 32 and len(data["games"]) <= 16
    assert sum(t["playoffs"] for t in data["teams"]) == pytest.approx(14, abs=0.01)
    assert sum(t["super_bowl"] for t in data["teams"]) == pytest.approx(1, abs=0.01)
    priced = next(g for g in data["games"] if g["game_id"] == game["game_id"])
    assert priced["home_win_probability"] == pytest.approx(0.1, abs=0.06)       # our pick was the visitors at 90%
    team = data["teams"][0]
    assert team["wins"] + team["losses"] + team["ties"] == 4
    # Where each team could finish: its seed chances add up to its playoff chance.
    for row in data["teams"]:
        assert len(row["seeds"]) == 7 and sum(row["seeds"]) == pytest.approx(row["playoffs"], abs=0.001)
        assert row["seeds"][0] == pytest.approx(row["top_seed"], abs=1e-4)
    assert sum(t["first_pick"] for t in data["teams"]) == pytest.approx(1, abs=0.01)
    assert sum(t["top5_pick"] for t in data["teams"]) == pytest.approx(5, abs=0.01)
    assert po.build(schedule, 2031) is None


def test_the_draft_order_is_the_clubs_that_missed_worst_record_first_ties_to_the_weaker_schedule():
    rng = np.random.default_rng(0)
    n = len(po.TEAMS)
    total = np.full((1, n), 9.0)
    total[0, [T["NYJ"], T["TEN"], T["CAR"]]] = [3.0, 3.0, 5.0]
    schedule = np.full((1, n), 0.5)
    schedule[0, T["NYJ"]], schedule[0, T["TEN"]] = 0.55, 0.45                 # Tennessee had the easier schedule
    made = np.zeros((1, n), dtype=bool)
    made[0, [T["BUF"], T["KC"]]] = True
    played = np.full((n, n), 17 / (n - 1))
    picks = po.draft_picks({"total": total, "schedule": schedule}, played, made, rng)
    assert picks[0, T["TEN"]] == 1 and picks[0, T["NYJ"]] == 2 and picks[0, T["CAR"]] == 3
    assert picks[0, T["BUF"]] == 0 and picks[0, T["KC"]] == 0                 # playoff clubs have no slot here
    assert sorted(picks[0][~made[0]]) == list(range(1, n - 1))                # everyone else gets one, once
