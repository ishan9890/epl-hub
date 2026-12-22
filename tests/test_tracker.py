import math

import pandas as pd
import pytest

from pipeline.tracker import attach_results, date_label, score_rounds, split_into_rounds
from tests.helpers import make_matches


def make_preds(rows):
    return pd.DataFrame(
        [
            {
                "snapshot": "pred_1",
                "date": pd.Timestamp(d),
                "home": h,
                "away": a,
                "p_home": ph,
                "p_draw": pd_,
                "p_away": pa,
                "pick": pick,
                "model_name": "Test",
            }
            for d, h, a, ph, pd_, pa, pick in rows
        ]
    )


def test_attach_results_matches_within_three_days_only():
    preds = make_preds(
        [
            ("2026-12-01", "A", "B", 0.5, 0.3, 0.2, "home"),
            ("2026-12-01", "C", "D", 0.5, 0.3, 0.2, "home"),
        ]
    )
    played = make_matches(
        [
            ("2026-12-03", "A", "B", 2, 1),  # moved by two days: still the same match
            ("2026-12-20", "C", "D", 0, 0),  # weeks later: a different fixture
        ]
    )
    out = attach_results(preds, played)
    assert out.loc[0, "FTR"] == "H"
    assert pd.isna(out.loc[1, "FTR"])


def test_score_rounds_counts_accuracy_and_log_loss():
    preds = make_preds(
        [
            ("2026-12-01", "A", "B", 0.6, 0.3, 0.1, "home"),
            ("2026-12-01", "C", "D", 0.6, 0.3, 0.1, "home"),
            ("2026-12-02", "E", "F", 0.6, 0.3, 0.1, "home"),
        ]
    )
    played = make_matches(
        [
            ("2026-11-01", "X", "Y", 1, 0),  # history for the baseline
            ("2026-12-01", "A", "B", 1, 0),
            ("2026-12-01", "C", "D", 1, 1),
        ]
    )
    rounds, summary = score_rounds(attach_results(preds, played), played)

    assert summary["matches_played"] == 2
    assert summary["matches_pending"] == 1
    assert summary["accuracy"] == 0.5
    assert summary["log_loss"] == round((-math.log(0.6) - math.log(0.3)) / 2, 3)
    assert summary["draw_actual_share"] == 0.5
    assert [m["correct"] for m in rounds[0]["matches"]] == [True, False, None]


def test_split_into_rounds_starts_new_round_when_a_team_repeats():
    played = make_matches(
        [
            ("2026-12-01", "A", "B", 1, 0),
            ("2026-12-01", "C", "D", 1, 0),
            ("2026-12-08", "A", "C", 1, 0),
        ]
    )
    rounds = split_into_rounds(played)
    assert [len(r) for r in rounds] == [2, 1]


@pytest.mark.parametrize(
    "first, last, expected",
    [
        ("2026-12-05", "2026-12-05", "5 Dec 2026"),
        ("2026-12-12", "2026-12-14", "12 to 14 Dec 2026"),
        ("2026-11-30", "2026-12-02", "30 Nov to 2 Dec 2026"),
        ("2026-12-30", "2027-01-02", "30 Dec 2026 to 2 Jan 2027"),
    ],
)
def test_date_label_is_short_and_has_no_leading_zeros(first, last, expected):
    assert date_label(pd.Timestamp(first), pd.Timestamp(last)) == expected


def without_odds(rows):
    return make_matches(rows).drop(columns=["mkt_home", "mkt_draw", "mkt_away"])


def test_market_is_scored_on_the_same_matches_as_the_model():
    preds = make_preds(
        [
            ("2026-12-01", "A", "B", 0.6, 0.3, 0.1, "home"),
            ("2026-12-01", "C", "D", 0.6, 0.3, 0.1, "home"),
        ]
    )
    preds["market"] = [{"home": 0.2, "draw": 0.3, "away": 0.5}, None]  # no odds for C v D
    played = without_odds(
        [("2026-11-01", "X", "Y", 1, 0), ("2026-12-01", "A", "B", 0, 1), ("2026-12-01", "C", "D", 1, 0)]
    )
    rounds, summary = score_rounds(attach_results(preds, played), played)

    assert summary["matches_played"] == 2
    assert summary["market"] == {
        "n": 1,
        "model_accuracy": 0.0,
        "market_accuracy": 1.0,
        "model_log_loss": round(-math.log(0.1), 3),
        "market_log_loss": round(-math.log(0.5), 3),
    }
    assert rounds[0]["market_log_loss"] is None  # would not cover the same matches


def test_market_falls_back_to_the_results_file_for_old_archives():
    preds = make_preds([("2026-12-01", "A", "B", 0.6, 0.3, 0.1, "home")])
    played = make_matches([("2026-11-01", "X", "Y", 1, 0), ("2026-12-01", "A", "B", 1, 0)])
    played[["mkt_home", "mkt_draw", "mkt_away"]] = [0.7, 0.2, 0.1]
    rounds, summary = score_rounds(attach_results(preds, played), played)

    assert rounds[0]["matches"][0]["market"] == {"home": 0.7, "draw": 0.2, "away": 0.1}
    assert rounds[0]["market_log_loss"] == summary["market"]["market_log_loss"] == round(-math.log(0.7), 3)


def test_no_market_section_without_any_odds():
    preds = make_preds([("2026-12-01", "A", "B", 0.6, 0.3, 0.1, "home")])
    played = without_odds([("2026-11-01", "X", "Y", 1, 0), ("2026-12-01", "A", "B", 1, 0)])
    rounds, summary = score_rounds(attach_results(preds, played), played)
    assert "market" not in summary
    assert rounds[0]["matches"][0]["market"] is None
