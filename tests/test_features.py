from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.features import build_features, core_features


def test_features_only_use_earlier_matches(league):
    """Changing a match's own score must not change that match's features."""
    data, features = build_features(league)
    last = data.index[-1]

    tampered = league.copy()
    row = tampered.index[tampered["Date"] == tampered["Date"].max()][0]
    tampered.loc[row, ["FTHG", "FTAG"]] = [9, 9]
    data2, _ = build_features(tampered)

    pd.testing.assert_series_equal(data.loc[last, features], data2.loc[last, features])


def test_rolling_form_needs_three_previous_matches(league):
    data, _ = build_features(league)
    first_a_home = data[data["HomeTeam"] == "A"].index[0]
    assert np.isnan(data.loc[first_a_home, "home_gf_avg"])


def test_upcoming_fixtures_get_features_but_no_target(league):
    upcoming = pd.DataFrame(
        {
            "Date": [league["Date"].max() + pd.Timedelta(days=7)],
            "HomeTeam": ["A"],
            "AwayTeam": ["D"],
            "mkt_home": [0.6],
            "mkt_draw": [0.25],
            "mkt_away": [0.15],
        }
    )
    data, features = build_features(league, upcoming)
    row = data.iloc[-1]
    assert row["HomeTeam"] == "A" and np.isnan(row["target"])
    assert row["diff_elo"] > 0  # the strong side is rated higher
    assert row[features].notna().all()


def test_target_encoding_matches_result(league):
    data, _ = build_features(league)
    mapping = {"H": 0, "D": 1, "A": 2}
    assert (data["target"] == data["FTR"].map(mapping)).all()


def test_odds_features_are_added_only_when_asked(league):
    _, plain = build_features(league, use_odds=False)
    data, extra = build_features(league, use_odds=True)
    assert [f for f in extra if f not in plain] == ["mkt_home", "mkt_draw", "mkt_away"]
    assert data["mkt_home"].eq(0.45).all()
    assert core_features(extra) == core_features(plain)


def test_fixture_without_odds_keeps_its_other_features(league, monkeypatch):
    monkeypatch.setattr("pipeline.odds.RAW", Path("does-not-exist"))
    upcoming = pd.DataFrame(
        {"Date": [league["Date"].max() + pd.Timedelta(days=7)], "HomeTeam": ["A"], "AwayTeam": ["D"]}
    )
    data, features = build_features(league, upcoming, use_odds=True)
    row = data.iloc[-1]
    assert row[["mkt_home", "mkt_draw", "mkt_away"]].isna().all()
    assert row[core_features(features)].notna().all()
