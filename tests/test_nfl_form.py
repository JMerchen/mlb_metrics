"""Tests for src/mlb_metrics/nfl_form.py: a team's running rating, game by
game. (scripts/backtest_nfl_form.py holds the test against real games.)"""

import numpy as np
import pandas as pd
import pytest

from mlb_metrics import config, nfl_form


def _games(rows):
    """(season, week, home, away, the home team's net EPA per play)."""
    return pd.DataFrame([{"season": s, "week": w, "gameday": f"{s}-09-{w:02d}", "game_id": f"{s}_{w:02d}_{a}_{h}", "home": h, "away": a,
                          "net": net, "home_points": 24.0, "away_points": 20.0} for s, w, h, a, net in rows])


def test_a_game_is_the_home_teams_net_epa_per_play_under_todays_codes():
    team_games = pd.DataFrame([
        {"game_id": "g1", "season": 2020, "week": 1, "team": "OAK", "opp": "KC", "home": 1.0, "epa_sum": 6.0, "plays": 60, "points": 27.0, "gameday": "2020-09-13"},
        {"game_id": "g1", "season": 2020, "week": 1, "team": "KC", "opp": "OAK", "home": 0.0, "epa_sum": -3.0, "plays": 50, "points": 20.0, "gameday": "2020-09-13"},
    ])
    table = nfl_form.game_table(team_games)
    assert len(table) == 1
    game = table.iloc[0]
    assert (game["home"], game["away"]) == ("LV", "KC")
    assert game["net"] == pytest.approx(6.0 / 60 - (-3.0 / 50))                # 0.10 a play made, less -0.06 allowed
    assert (game["home_points"], game["away_points"]) == (27.0, 20.0)


def test_everyone_starts_at_zero_and_a_game_moves_both_teams_by_a_share_of_the_surprise():
    history = nfl_form.run_ratings(_games([(2020, 1, "KC", "DEN", 0.2), (2020, 2, "KC", "LV", 0.2)]), game_share=0.1, season_keep=0.5)
    first = history[history["week"] == 1].set_index("team")
    assert first.loc["KC", "before"] == 0 and first.loc["DEN", "before"] == 0
    assert first.loc["KC", "after"] == pytest.approx(0.02) and first.loc["DEN", "after"] == pytest.approx(-0.02)
    # Second game: Kansas City was expected to be 0.02 better than a team at zero, and was 0.2 better.
    second = history[history["week"] == 2].set_index("team")
    assert second.loc["KC", "expected"] == pytest.approx(0.02)
    assert second.loc["KC", "change"] == pytest.approx(0.1 * (0.2 - 0.02))
    assert second.loc["LV", "after"] == pytest.approx(-0.018)
    # The league always averages zero.
    assert history.groupby("team")["after"].last().sum() == pytest.approx(0)


def test_beating_a_strong_team_counts_for_more_than_beating_a_weak_one():
    opener = [(2020, 1, "KC", "DEN", 0.4), (2020, 1, "LV", "LAC", -0.4)]       # Kansas City and the Chargers start strong
    strong = nfl_form.run_ratings(_games(opener + [(2020, 2, "BUF", "KC", 0.1)]), game_share=0.1, season_keep=0.5)
    weak = nfl_form.run_ratings(_games(opener + [(2020, 2, "BUF", "DEN", 0.1)]), game_share=0.1, season_keep=0.5)
    gain = lambda history: history[(history["team"] == "BUF")]["change"].iloc[0]
    assert gain(strong) > gain(weak) > 0


def test_between_seasons_a_rating_keeps_a_share_of_itself():
    history = nfl_form.run_ratings(_games([(2020, 1, "KC", "DEN", 0.4), (2021, 1, "KC", "LV", 0.0)]), game_share=0.1, season_keep=0.5)
    kc = history[history["team"] == "KC"]
    assert kc["after"].iloc[0] == pytest.approx(0.04)
    assert kc["before"].iloc[1] == pytest.approx(0.02)                          # halved over the winter
    # A team that did not play in the new season yet is pulled too, when it next does.
    later = nfl_form.run_ratings(_games([(2020, 1, "KC", "DEN", 0.4), (2021, 1, "KC", "LV", 0.0), (2021, 2, "DEN", "LV", 0.0)]), 0.1, 0.5)
    assert later[(later["team"] == "DEN") & (later["season"] == 2021)]["before"].iloc[0] == pytest.approx(-0.02)
    # The settings on file are the tested ones.
    default = nfl_form.run_ratings(_games([(2020, 1, "KC", "DEN", 0.4)]))
    assert default[default["team"] == "KC"]["after"].iloc[0] == pytest.approx(0.4 * config.NFL_FORM_GAME_SHARE)


def test_the_trend_is_the_last_games_changes_added_up_and_its_score_is_where_that_ranks():
    rng = np.random.default_rng(0)
    teams = ["KC", "DEN", "LV", "LAC"]
    rows = []
    for week in range(1, 13):
        a, b, c, d = rng.permutation(teams)
        rows += [(2020, week, a, b, float(rng.normal(0, 0.25))), (2020, week, c, d, float(rng.normal(0, 0.25)))]
    history = nfl_form.add_trend(nfl_form.run_ratings(_games(rows), 0.1, 0.5), games=3)
    kc = history[history["team"] == "KC"].reset_index(drop=True)
    assert kc["trend"].iloc[5] == pytest.approx(kc["change"].iloc[3:6].sum())
    assert kc["trend"].iloc[0] == pytest.approx(kc["change"].iloc[0])           # a first game counts what there is
    assert history["trend_score"].between(0, 100).all()
    ranked = history.sort_values("trend")
    assert ranked["trend_score"].is_monotonic_increasing                        # a bigger rise never scores lower
    assert ranked["trend_score"].iloc[0] < 10 and ranked["trend_score"].iloc[-1] > 90
    # The winter's pull is not part of a trend: it is built from the games' own changes.
    two = nfl_form.add_trend(nfl_form.run_ratings(_games([(2020, 1, "KC", "DEN", 0.4), (2021, 1, "KC", "LV", 0.0)]), 0.1, 0.5), games=2)
    kc2 = two[two["team"] == "KC"]
    assert kc2["trend"].iloc[1] == pytest.approx(kc2["change"].sum()) and kc2["trend"].iloc[1] != pytest.approx(kc2["after"].iloc[1])


def test_build_gives_each_team_its_games_and_where_it_stands(tmp_path, monkeypatch):
    games = _games([(2020, 1, "KC", "DEN", 0.4), (2020, 2, "LV", "KC", -0.2), (2021, 1, "DEN", "LV", 0.3), (2021, 2, "KC", "LV", 0.1)])
    monkeypatch.setattr(nfl_form, "load_games", lambda raw_dir, first, last: games)
    data = nfl_form.build(str(tmp_path), 2021)
    assert data["first_season"] == config.NFL_FORM_FIRST_SEASON and data["season"] == 2021 and data["through_week"] == 2
    assert [t["team"] for t in data["teams"]][0] == "KC" and [t["rank"] for t in data["teams"]] == [1, 2, 3]
    kc = data["teams"][0]
    assert len(kc["games"]) == 3 and kc["games"][0][:5] == [2020, 1, "2020-09-01", "DEN", 1]
    assert kc["games"][-1][6] == kc["rating"]
    # This season's change is measured from where the winter left it.
    start_2021 = kc["games"][1][6] * config.NFL_FORM_SEASON_KEEP
    assert kc["season_change"] == pytest.approx(kc["rating"] - start_2021, abs=2e-4)
    assert sum(t["rating"] for t in data["teams"]) == pytest.approx(0, abs=1e-3)
    monkeypatch.setattr(nfl_form, "load_games", lambda raw_dir, first, last: games.iloc[0:0])
    assert nfl_form.build(str(tmp_path), 2021) is None
