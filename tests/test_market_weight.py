import numpy as np
import pandas as pd
import pytest

from pipeline import market_weight_check as mw
from pipeline import odds

MODEL = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
MARKET = np.array([[0.7, 0.2, 0.1], [np.nan, np.nan, np.nan]])


def test_mix_is_a_weighted_average_and_keeps_the_model_without_odds():
    out = odds.mix_with_market(MODEL, MARKET, 0.75)
    assert out[0] == pytest.approx([0.65, 0.225, 0.125])
    assert out[1] == pytest.approx(MODEL[1])
    assert out.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_weight_zero_is_the_model_and_one_is_the_market():
    assert odds.mix_with_market(MODEL, MARKET, 0.0) == pytest.approx(MODEL)
    assert odds.mix_with_market(MODEL, MARKET, 1.0)[0] == pytest.approx(MARKET[0])


def test_older_seasons_use_the_betbrain_average_before_bet365():
    table = pd.DataFrame(
        {"BbAvH": [2.0], "BbAvD": [4.0], "BbAvA": [4.0], "B365H": [9.0], "B365D": [9.0], "B365A": [9.0]}
    )
    assert odds.implied_probabilities(table).iloc[0].to_numpy() == pytest.approx([0.5, 0.25, 0.25])


def test_chosen_weight_minimises_log_loss_and_ties_go_to_the_smaller():
    assert mw.choose_weight({0.0: 1.0, 0.5: 0.9, 1.0: 0.95}) == 0.5
    assert mw.choose_weight({1.0: 0.9, 0.5: 0.9, 0.0: 1.0}) == 0.5


def test_weight_follows_whichever_source_is_right():
    y = np.zeros(4, dtype=int)
    good, bad = np.tile([0.8, 0.1, 0.1], (4, 1)), np.tile([0.2, 0.4, 0.4], (4, 1))
    assert mw.choose_weight(mw.weight_curve(bad, good, y)) == 1.0
    assert mw.choose_weight(mw.weight_curve(good, bad, y)) == 0.0


@pytest.mark.parametrize(
    ("change", "expected"),
    [({}, True), ({"diff": -0.004}, False), ({"blocks_better": 3}, False), ({"worst_block": 0.02}, False)],
)
def test_adoption_rule_needs_all_three_conditions(change, expected):
    r = {"diff": -0.01, "diff_2se": 0.005, "blocks_better": 5, "worst_block": 0.002}
    assert mw.passes(r | change) is expected
