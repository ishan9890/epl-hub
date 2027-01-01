"""A round saved more than once (a second weekly run after it started) is one round, each match counted once."""

import json

import pandas as pd
import pytest

from pipeline import fixtures_fpl, kickoffs
from pipeline.kickoffs import kickoff_times
from pipeline.shadow_check import load_shadow
from pipeline.tracker import attach_results, load_snapshots, one_prediction_per_match, score_rounds
from tests.helpers import make_matches

BEFORE = "2026-12-29T07:40:00+00:00"  # saved before the round
MIDWAY = "2026-12-29T22:39:00+00:00"  # saved after A v B had been played


def match(date, home, away, p_home, kickoff=None):
    rest = round((1 - p_home) / 2, 3)
    return {
        "date": date,
        "kickoff": kickoff,
        "home": home,
        "away": away,
        "probs": {"home": p_home, "draw": rest, "away": rest},
        "pick": "home",
    }


def snapshots(tmp_path, *snaps):
    """Write (name, generated_at, model, matches) archives and read them back as the tracker does."""
    for name, generated_at, model, matches in snaps:
        snap = {"generated_at": generated_at, "model": {"model_name": model}, "matches": matches}
        (tmp_path / f"pred_{name}.json").write_text(json.dumps(snap), encoding="utf-8")
    return load_snapshots(tmp_path)


def with_kickoffs(rows, times):
    played = make_matches(rows)
    played["kickoff"] = pd.to_datetime(times, utc=True)
    return played


def split_round(tmp_path, second_model="Test"):
    return snapshots(
        tmp_path,
        ("2026-12-29", BEFORE, "Test", [match("2026-12-29", "A", "B", 0.5), match("2026-12-30", "C", "D", 0.5)]),
        ("2026-12-30", MIDWAY, second_model, [match("2026-12-30", "C", "D", 0.8)]),
    )


PLAYED = with_kickoffs(
    [("2026-11-01", "X", "Y", 1, 0), ("2026-12-29", "A", "B", 1, 0), ("2026-12-30", "C", "D", 1, 0)],
    ["2026-11-01T15:00Z", "2026-12-29T19:30Z", "2026-12-30T19:30Z"],
)


def test_round_saved_twice_is_one_round_with_the_last_predictions(tmp_path):
    preds = one_prediction_per_match(attach_results(split_round(tmp_path), PLAYED))
    rounds, summary = score_rounds(preds, PLAYED)

    assert summary["rounds"] == 1
    assert summary["matches_played"] == 2
    assert rounds[0]["snapshot"] == "pred_2026-12-29"
    assert rounds[0]["label"] == "29 to 30 Dec 2026"
    assert [m["probs"]["home"] for m in rounds[0]["matches"]] == [0.5, 0.8]


def test_draws_are_credited_to_the_model_that_made_each_prediction(tmp_path):
    preds = one_prediction_per_match(attach_results(split_round(tmp_path, "New"), PLAYED))
    rounds, summary = score_rounds(preds, PLAYED)
    assert [(d["model_name"], d["n"]) for d in summary["draws_by_model"]] == [("Test", 1), ("New", 1)]
    assert rounds[0]["model_name"] == "Test, then New"


@pytest.mark.parametrize(
    "kickoff, expected",
    [
        ("2026-12-30T19:30Z", 0.8),  # both saved before kickoff: the later one
        ("2026-12-29T20:00Z", 0.5),  # the later one came after kickoff
    ],
)
def test_only_predictions_saved_before_kickoff_are_used(tmp_path, kickoff, expected):
    played = with_kickoffs([("2026-12-30", "C", "D", 1, 0)], [kickoff])
    preds = one_prediction_per_match(attach_results(split_round(tmp_path), played))
    assert preds.loc[preds["home"] == "C", "p_home"].tolist() == [expected]


def test_prediction_known_to_be_late_is_not_counted(tmp_path, capsys):
    preds = snapshots(tmp_path, ("2026-12-30", MIDWAY, "Test", [match("2026-12-30", "C", "D", 0.5)]))
    played = with_kickoffs([("2026-12-30", "C", "D", 1, 0)], ["2026-12-29T20:00Z"])
    assert one_prediction_per_match(attach_results(preds, played)).empty
    assert "C v D" in capsys.readouterr().out


def test_saved_kickoff_is_used_until_the_result_is_in(tmp_path):
    morning = "2026-12-30T08:00:00+00:00"  # match day, before kickoff
    preds = snapshots(
        tmp_path,
        ("2026-12-29", BEFORE, "Test", [match("2026-12-30", "C", "D", 0.5, "2026-12-30T19:30:00+00:00")]),
        ("2026-12-30", morning, "Test", [match("2026-12-30", "C", "D", 0.8, "2026-12-30T19:30:00+00:00")]),
    )
    out = one_prediction_per_match(attach_results(preds, PLAYED.iloc[:1]))
    assert out["p_home"].tolist() == [0.8]


def test_without_any_kickoff_time_match_day_predictions_lose_to_earlier_ones(tmp_path):
    morning = "2026-12-30T08:00:00+00:00"
    preds = snapshots(
        tmp_path,
        ("2026-12-29", BEFORE, "Test", [match("2026-12-30", "C", "D", 0.5)]),
        ("2026-12-30", morning, "Test", [match("2026-12-30", "C", "D", 0.8)]),
    )
    out = one_prediction_per_match(attach_results(preds, make_matches([("2026-11-01", "X", "Y", 1, 0)])))
    assert out["p_home"].tolist() == [0.5]


def test_postponed_match_predicted_again_weeks_later_stays_in_its_new_round(tmp_path):
    preds = snapshots(
        tmp_path,
        ("2026-12-29", BEFORE, "Test", [match("2026-12-30", "C", "D", 0.5)]),
        ("2027-02-09", "2027-02-08T09:00:00+00:00", "Test", [match("2027-02-09", "C", "D", 0.8)]),
    )
    played = with_kickoffs([("2027-02-09", "C", "D", 1, 0)], ["2027-02-09T19:30Z"])
    out = one_prediction_per_match(attach_results(preds, played))
    assert out["snapshot"].tolist() == ["pred_2026-12-29", "pred_2027-02-09"]
    assert out["FTR"].notna().tolist() == [False, True]


def test_shadow_records_are_counted_once_and_keep_their_own_grid(tmp_path):
    for name, generated_at, p, cell in [("2026-12-29", BEFORE, 0.5, 0.1), ("2026-12-30", MIDWAY, 0.8, 0.9)]:
        probs = match("2026-12-30", "C", "D", p)["probs"]
        record = {"date": "2026-12-30", "home": "C", "away": "D", "p_blend2": probs, "p_blend3": probs}
        snap = {"generated_at": generated_at, "matches": [record | {"grid": [[cell]]}]}
        (tmp_path / f"shadow_{name}.json").write_text(json.dumps(snap), encoding="utf-8")
    preds, grids = load_shadow(tmp_path)
    out = one_prediction_per_match(attach_results(preds, PLAYED))
    assert out["b3_home"].tolist() == [0.8]
    assert grids[out["pid"]].ravel().tolist() == [0.9]


def test_kickoff_times_are_uk_local_and_may_be_missing():
    table = pd.DataFrame({"Date": ["30/12/2026", "15/08/2026", "16/08/2026"], "Time": ["19:30", "15:00", None]})
    out = kickoff_times(table)
    assert out[0] == pd.Timestamp("2026-12-30T19:30Z")
    assert out[1] == pd.Timestamp("2026-08-15T14:00Z")  # British Summer Time
    assert pd.isna(out[2])
    assert kickoff_times(table[["Date"]]).isna().all()  # seasons before 2019/20 have no times


def test_kickoffs_are_read_from_the_fixture_and_results_files(tmp_path, monkeypatch):
    monkeypatch.setattr(fixtures_fpl, "RAW", tmp_path)
    monkeypatch.setattr(fixtures_fpl, "OUT", tmp_path / "fixtures_fpl.csv")
    monkeypatch.setattr(kickoffs, "RAW", tmp_path)
    fixture = {"finished": False, "event": 20, "kickoff_time": "2099-01-01T20:00:00Z", "team_h": 1, "team_a": 2}
    replies = {"bootstrap-static/": {"teams": [{"id": 1, "name": "Leeds"}, {"id": 2, "name": "Spurs"}]}}
    monkeypatch.setattr(fixtures_fpl, "get_json", lambda path: replies.get(path, [fixture]))
    fixtures_fpl.download_fpl_fixtures()
    assert kickoffs.load_fixture_kickoffs() == {("Leeds", "Tottenham"): "2099-01-01T20:00:00+00:00"}

    (tmp_path / "E0_2627.csv").write_text("Date,Time,HomeTeam,AwayTeam\n30/12/2026,19:30,C,D\n", encoding="utf-8")
    out = kickoffs.attach_kickoffs(PLAYED.drop(columns="kickoff"), seasons=["2627"])
    assert out["kickoff"].notna().tolist() == [False, False, True]
    assert out["kickoff"].iloc[2] == pd.Timestamp("2026-12-30T19:30Z")
