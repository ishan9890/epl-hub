import numpy as np
import pandas as pd

from pipeline.features import build_features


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
