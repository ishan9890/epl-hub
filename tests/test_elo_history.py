import pytest

from pipeline import elo
from pipeline.elo_history import season_history
from tests.helpers import make_matches


def two_seasons():
    matches = make_matches(
        [
            ("2026-05-01", "A", "B", 3, 0),
            ("2026-08-01", "B", "A", 1, 1),
            ("2026-08-08", "A", "C", 0, 2),
        ]
    )
    matches.loc[0, "season"] = "2526"
    return matches


def by_team(clubs):
    return {c["team"]: c for c in clubs}


def test_only_the_requested_season_is_listed_but_ratings_carry_over():
    clubs = by_team(season_history(two_seasons(), season="2627"))
    assert len(clubs["A"]["matches"]) == 2
    assert clubs["A"]["start"] > elo.NEW_TEAM > clubs["B"]["start"]
    assert clubs["C"]["start"] == elo.NEW_TEAM


def test_results_are_told_from_each_clubs_side():
    clubs = by_team(season_history(two_seasons(), season="2627"))
    last_a, last_c = clubs["A"]["matches"][-1], clubs["C"]["matches"][-1]
    assert (last_a["opponent"], last_a["venue"], last_a["gf"], last_a["ga"]) == ("C", "H", 0, 2)
    assert (last_c["opponent"], last_c["venue"], last_c["gf"], last_c["ga"]) == ("A", "A", 2, 0)


def test_rating_is_the_one_after_the_last_match_and_clubs_are_strongest_first():
    clubs = season_history(two_seasons(), season="2627")
    ratings = [c["rating"] for c in clubs]
    assert ratings == sorted(ratings, reverse=True)
    for club in clubs:
        assert club["rating"] == club["matches"][-1]["rating"]


def test_ratings_match_what_the_model_sees_before_the_next_match():
    matches = two_seasons()
    club = by_team(season_history(matches, season="2627"))["A"]
    before = elo.compute_elo(matches)
    assert club["start"] == pytest.approx(before.loc[1, "elo_away"], abs=0.05)
    assert club["matches"][0]["rating"] == pytest.approx(before.loc[2, "elo_home"], abs=0.05)


def test_season_without_results_gives_no_clubs():
    assert season_history(two_seasons(), season="2728") == []
