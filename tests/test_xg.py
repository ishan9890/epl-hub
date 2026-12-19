import numpy as np
import pandas as pd
import pytest

from pipeline import xg
from pipeline.features import build_features, core_features, is_xg_feature


def player_rows():
    """Two matches in the archive's per-player format, one of them before xG existed."""
    return pd.DataFrame(
        {
            "team": ["Man Utd", "Man Utd", "Spurs", "Arsenal", "Chelsea"],
            "was_home": [True, True, False, True, False],
            "fixture": [1, 1, 1, 2, 2],
            "expected_goals": [0.8, 0.45, 1.1, 0.0, 0.0],
            "kickoff_time": ["2023-08-14T19:00:00Z"] * 3 + ["2023-08-12T23:30:00Z"] * 2,
        }
    )


def test_archive_rows_become_one_row_per_match():
    table = xg.match_xg_from_players(player_rows())
    assert list(table.columns) == xg.COLUMNS
    assert len(table) == 1  # the match with no xG at all is dropped
    row = table.iloc[0]
    assert (row["HomeTeam"], row["AwayTeam"]) == ("Man United", "Tottenham")  # football-data names
    assert row["xg_home"] == pytest.approx(1.25)
    assert row["xg_away"] == pytest.approx(1.1)


def test_dates_use_the_uk_calendar_day():
    # 23:30 UTC in August is 00:30 the next day in London
    assert xg.uk_date("2023-08-12T23:30:00Z") == "13/08/2023"
    assert xg.uk_date("2023-12-12T23:30:00Z") == "12/12/2023"


def test_current_season_from_the_fpl_api(monkeypatch):
    responses = {
        "bootstrap-static/": {
            "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Spurs"}],
            "events": [{"id": 1, "finished": True}, {"id": 2, "finished": False}, {"id": 3, "finished": True}],
        },
        "fixtures/": [
            {
                "id": 100,
                "event": 1,
                "finished": True,
                "kickoff_time": "2026-08-22T14:00:00Z",
                "team_h": 1,
                "team_a": 2,
                "stats": [{"identifier": "bps", "h": [{"element": 10}], "a": [{"element": 20}]}],
            },
            {
                "id": 101,
                "event": 2,
                "finished": False,
                "kickoff_time": "2026-08-29T14:00:00Z",
                "team_h": 2,
                "team_a": 1,
                "stats": [],
            },
            {
                "id": 102,
                "event": 3,
                "finished": True,
                "kickoff_time": "2026-09-05T14:00:00Z",
                "team_h": 2,
                "team_a": 1,
                "stats": [{"identifier": "bps", "h": [{"element": 30}], "a": []}],
            },
        ],
        "event/1/live/": {
            "elements": [
                {"id": 10, "stats": {"expected_goals": "1.20"}, "explain": [{"fixture": 100}]},
                {"id": 20, "stats": {"expected_goals": "0.40"}, "explain": [{"fixture": 100}]},
                # player 30 is not on the bonus-points list, so his match history is used
                {"id": 30, "stats": {"expected_goals": "0.30"}, "explain": [{"fixture": 100}]},
                {"id": 40, "stats": {"expected_goals": "0.00"}, "explain": [{"fixture": 100}]},
            ]
        },
        "event/3/live/": {
            "elements": [{"id": 30, "stats": {"expected_goals": "0.50"}, "explain": [{"fixture": 102}]}],
        },
        "element-summary/30/": {
            "history": [
                {"round": 1, "fixture": 100, "was_home": False, "expected_goals": "0.30"},
                {"round": 3, "fixture": 102, "was_home": True, "expected_goals": "0.50"},
            ]
        },
    }
    monkeypatch.setattr(xg, "get_json", lambda path: responses[path])
    table = xg.download_current()
    assert len(table) == 2  # the unfinished gameweek is left out
    row = table.iloc[0]
    assert (row["HomeTeam"], row["AwayTeam"]) == ("Arsenal", "Tottenham")
    assert row["xg_home"] == pytest.approx(1.2)
    assert row["xg_away"] == pytest.approx(0.7)  # player 30 counts for the away side
    # gameweek 3 was already credited from the live feed, so his history must not add it again
    assert table.iloc[1]["xg_home"] == pytest.approx(0.5)


def with_xg(league):
    played = league.copy()
    played["xg_home"] = played["FTHG"] * 0.9 + 0.2
    played["xg_away"] = played["FTAG"] * 0.9 + 0.2
    return played


def test_xg_features_are_added_only_when_asked(league):
    _, plain = build_features(with_xg(league), use_xg=False)
    _, extra = build_features(with_xg(league), use_xg=True)
    added = [f for f in extra if f not in plain]
    assert sorted(added) == sorted(
        ["home_xg_avg", "home_xga_avg", "away_xg_avg", "away_xga_avg", "diff_xg", "diff_xga"]
    )
    assert all(is_xg_feature(f) for f in added)
    assert core_features(extra) == core_features(plain)


def test_xg_features_only_use_earlier_matches(league):
    played = with_xg(league)
    data, features = build_features(played, use_xg=True)
    last = data.index[-1]
    tampered = played.copy()
    tampered.loc[tampered.index[-1], ["xg_home", "xg_away"]] = [9.0, 9.0]
    data2, _ = build_features(tampered, use_xg=True)
    pd.testing.assert_series_equal(data.loc[last, features], data2.loc[last, features])


def test_xg_form_is_the_mean_of_the_previous_matches(league):
    played = with_xg(league)
    data, _ = build_features(played, use_xg=True)
    last = data.index[-1]
    team = data.loc[last, "HomeTeam"]
    earlier = data.iloc[:-1]
    own = np.concatenate(
        [
            earlier.loc[earlier["HomeTeam"] == team, ["Date", "xg_home"]].to_numpy(),
            earlier.loc[earlier["AwayTeam"] == team, ["Date", "xg_away"]].to_numpy(),
        ]
    )
    own = own[np.argsort(own[:, 0])][-5:, 1].astype(float)
    assert data.loc[last, "home_xg_avg"] == pytest.approx(own.mean())


def test_missing_xg_leaves_core_features_intact(league):
    played = with_xg(league)
    played.loc[: len(played) // 2, ["xg_home", "xg_away"]] = np.nan  # xG only for later matches
    data, features = build_features(played, use_xg=True)
    plain, _ = build_features(played, use_xg=False)
    core = core_features(features)
    pd.testing.assert_frame_equal(data[core], plain[core])
    assert data[[f for f in features if is_xg_feature(f)]].iloc[-1].notna().all()
