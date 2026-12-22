import numpy as np
import pandas as pd
import pytest

from pipeline import odds


def test_margin_is_removed_and_probabilities_sum_to_one():
    table = pd.DataFrame({"AvgH": [2.0], "AvgD": [3.5], "AvgA": [4.0]})
    p = odds.implied_probabilities(table).iloc[0]
    raw = np.array([1 / 2.0, 1 / 3.5, 1 / 4.0])
    assert p.sum() == pytest.approx(1.0)
    assert p.to_numpy() == pytest.approx(raw / raw.sum())


def test_bet365_fills_a_missing_average_and_bad_rows_stay_empty():
    table = pd.DataFrame(
        {
            "AvgH": [np.nan, 1.5, np.nan],
            "AvgD": [np.nan, 4.0, np.nan],
            "AvgA": [np.nan, 6.0, np.nan],
            "B365H": [2.5, 9.9, np.nan],
            "B365D": [3.2, 9.9, 3.0],
            "B365A": [2.9, 9.9, 3.0],
        }
    )
    p = odds.implied_probabilities(table)
    assert p.loc[0, "mkt_home"] == pytest.approx((1 / 2.5) / (1 / 2.5 + 1 / 3.2 + 1 / 2.9))
    assert p.loc[1, "mkt_home"] == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 4.0 + 1 / 6.0))  # average wins
    assert p.loc[2].isna().all()


def test_closing_odds_are_never_read():
    table = pd.DataFrame({"AvgCH": [1.2], "AvgCD": [6.0], "AvgCA": [12.0]})
    assert odds.implied_probabilities(table).isna().all(axis=None)


def test_attach_odds_matches_on_date_and_teams():
    matches = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-12-19", "2026-12-20"]),
            "HomeTeam": ["Arsenal", "Chelsea"],
            "AwayTeam": ["Everton", "Fulham"],
        }
    )
    table = pd.DataFrame(
        {
            "Date": ["19/12/2026"],
            "HomeTeam": ["Arsenal"],
            "AwayTeam": ["Everton"],
            "AvgH": [1.5],
            "AvgD": [4.0],
            "AvgA": [6.0],
        }
    )
    out = odds.attach_odds(matches, odds._with_probabilities(table))
    assert len(out) == 2
    assert out.loc[0, "mkt_home"] > 0.5
    assert out.loc[1, odds.FEATURES].isna().all()
