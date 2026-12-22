import pytest

from pipeline import elo
from tests.helpers import make_matches


def test_expected_home_is_one_half_when_home_advantage_cancels_out():
    assert elo.expected_home(1500, 1500 + elo.HOME_ADV) == pytest.approx(0.5)


def test_expected_home_rises_with_rating_gap():
    assert elo.expected_home(1600, 1500) > elo.expected_home(1500, 1500) > elo.expected_home(1400, 1500)


def test_ratings_are_recorded_before_the_match_is_played():
    matches = make_matches([("2026-08-01", "A", "B", 2, 0)])
    out = elo.compute_elo(matches)
    assert out.loc[0, "elo_home"] == elo.NEW_TEAM
    assert out.loc[0, "elo_away"] == elo.NEW_TEAM


def test_updates_are_zero_sum_and_reward_the_winner():
    matches = make_matches(
        [
            ("2026-08-01", "A", "B", 2, 0),
            ("2026-08-08", "B", "A", 1, 1),
        ]
    )
    out = elo.compute_elo(matches)
    a_rating, b_rating = out.loc[1, "elo_away"], out.loc[1, "elo_home"]
    assert a_rating > elo.NEW_TEAM > b_rating
    assert a_rating + b_rating == pytest.approx(2 * elo.NEW_TEAM)


def test_unplayed_fixture_does_not_change_ratings():
    matches = make_matches(
        [
            ("2026-08-01", "A", "B", None, None),
            ("2026-08-08", "A", "B", 1, 0),
        ]
    )
    out = elo.compute_elo(matches)
    assert out.loc[1, "elo_home"] == elo.NEW_TEAM


def test_output_is_in_date_order_even_if_input_is_not():
    matches = make_matches(
        [
            ("2026-08-08", "A", "B", 1, 0),
            ("2026-08-01", "C", "D", 1, 0),
        ]
    )
    out = elo.compute_elo(matches)
    assert list(out["HomeTeam"]) == ["C", "A"]
    assert out["Date"].is_monotonic_increasing


def test_home_draw_between_equal_teams_costs_the_home_side_exactly_its_edge():
    matches = make_matches(
        [
            ("2026-08-01", "A", "B", 1, 1),
            ("2026-08-08", "A", "B", 0, 0),
        ]
    )
    out = elo.compute_elo(matches)
    expected_change = elo.K * (0.5 - elo.expected_home(elo.NEW_TEAM, elo.NEW_TEAM))
    assert out.loc[1, "elo_home"] == pytest.approx(elo.NEW_TEAM + expected_change)
    assert expected_change < 0


def test_rating_after_a_match_is_the_rating_before_the_next():
    matches = make_matches(
        [
            ("2026-08-01", "A", "B", 2, 0),
            ("2026-08-08", "B", "A", 1, 1),
            ("2026-08-15", "A", "B", None, None),
        ]
    )
    out = elo.compute_elo(matches)
    assert out.loc[0, "elo_home_after"] == out.loc[1, "elo_away"]
    assert out.loc[1, "elo_home_after"] == out.loc[2, "elo_away"]
    assert out.loc[2, "elo_home_after"] == out.loc[2, "elo_home"]
