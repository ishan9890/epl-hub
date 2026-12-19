import json

import numpy as np
import pytest

from pipeline import dixon_coles as dc
from pipeline import season
from tests.helpers import make_matches

SIDE = dc.MAX_GOALS + 1


def certain(home_goals, away_goals):
    """A scoreline grid where one result is certain."""
    grid = np.zeros((SIDE, SIDE))
    grid[home_goals, away_goals] = 1.0
    return grid


@pytest.fixture
def half_season():
    # three clubs; each pairing played once at home by the first-named club
    return make_matches(
        [
            ("2026-08-01", "A", "B", 2, 0),
            ("2026-08-08", "B", "C", 1, 1),
            ("2026-08-15", "C", "A", 0, 3),
        ]
    )


def test_current_standings(half_season):
    teams, rows = season.current_standings(half_season)
    assert teams == ["A", "B", "C"]
    assert rows["A"] == {"played": 2, "points": 6, "gf": 5, "ga": 0}
    assert rows["B"] == {"played": 2, "points": 1, "gf": 1, "ga": 3}
    assert rows["C"] == {"played": 2, "points": 1, "gf": 1, "ga": 4}


def test_remaining_fixtures_are_the_unplayed_home_and_away_pairings(half_season):
    teams, _ = season.current_standings(half_season)
    remaining = season.remaining_fixtures(half_season, teams)
    assert sorted(remaining) == [("A", "C"), ("B", "A"), ("C", "B")]


def test_simulation_with_certain_results_gives_exact_table(half_season):
    teams, rows = season.current_standings(half_season)
    fixtures = [("A", "C"), ("B", "A"), ("C", "B")]
    grids = np.stack([certain(1, 0), certain(0, 0), certain(2, 1)])  # A win, draw, C win
    points, positions = season.simulate(teams, rows, fixtures, grids, n_sims=50)

    assert (points == [10, 2, 4]).all()
    assert (positions == [1, 3, 2]).all()


def test_ties_on_points_are_split_by_goal_difference(half_season):
    teams, rows = season.current_standings(half_season)
    fixtures = [("A", "C"), ("B", "A"), ("C", "B")]
    grids = np.stack([certain(0, 0), certain(0, 0), certain(0, 0)])
    _, positions = season.simulate(teams, rows, fixtures, grids, n_sims=20)
    # all draws: B and C both finish on 3 points, B with GD -2 and C with GD -3, so B is always 2nd
    assert (positions[:, 1] == 2).all()
    assert (positions[:, 2] == 3).all()


def test_summary_probabilities_are_consistent(half_season):
    teams, rows = season.current_standings(half_season)
    fixtures = season.remaining_fixtures(half_season, teams)
    model = dc.fit(
        half_season["HomeTeam"],
        half_season["AwayTeam"],
        half_season["FTHG"],
        half_season["FTAG"],
        half_season["Date"],
        half_season["Date"].max(),
    )
    grids = dc.predict_grids(model, [h for h, _ in fixtures], [a for _, a in fixtures])
    points, positions = season.simulate(teams, rows, fixtures, grids, n_sims=2_000)
    summary = season.summarise(teams, rows, points, positions)

    for r in summary:
        assert sum(r["position_probs"]) == pytest.approx(1.0, abs=1e-3)
        assert r["expected_points"] >= r["points"]
    assert sum(r["p_title"] for r in summary) == pytest.approx(1.0, abs=1e-3)
    assert [r["projected_pos"] for r in summary] == [1, 2, 3]


def test_same_seed_gives_same_projection(half_season):
    teams, rows = season.current_standings(half_season)
    fixtures = season.remaining_fixtures(half_season, teams)
    grids = np.full((len(fixtures), SIDE, SIDE), 1 / SIDE**2)
    first = season.simulate(teams, rows, fixtures, grids, n_sims=500)
    second = season.simulate(teams, rows, fixtures, grids, n_sims=500)
    assert (first[1] == second[1]).all()


def test_index_lists_archives_newest_first(tmp_path):
    for day, played in (("2026-12-07", 140), ("2026-12-14", 150)):
        (tmp_path / f"projection_{day}.json").write_text(
            json.dumps(
                {
                    "results_up_to": day,
                    "matches_played": played,
                    "generated_at": f"{day}T08:00:00+00:00",
                }
            )
        )
    index = season.update_index(tmp_path, {"season": "2627"})
    assert [p["results_up_to"] for p in index["projections"]] == ["2026-12-14", "2026-12-07"]
    assert index["projections"][0]["file"] == "season_history/projection_2026-12-14.json"


def test_champions_league_chance_covers_the_top_five():
    teams = [f"T{i}" for i in range(1, 8)]
    standings = {t: {"played": 0, "points": 0, "gf": 0, "ga": 0} for t in teams}
    # every simulation finishes in team order: T1 first, T7 last
    positions = np.tile(np.arange(1, 8), (10, 1))
    points = np.tile(np.arange(7, 0, -1), (10, 1)).astype(float)
    summary = {r["team"]: r for r in season.summarise(teams, standings, points, positions)}

    assert season.CHAMPIONS_LEAGUE == 5
    assert [summary[t]["p_champions_league"] for t in teams] == [1, 1, 1, 1, 1, 0, 0]
