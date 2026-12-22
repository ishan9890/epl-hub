import numpy as np
import pandas as pd

from pipeline.predict import market_probs


def test_market_probs_are_rounded_and_missing_odds_give_none():
    row = pd.Series({"mkt_home": 0.51234, "mkt_draw": 0.25, "mkt_away": 0.23766})
    assert market_probs(row) == {"home": 0.512, "draw": 0.25, "away": 0.238}
    row["mkt_draw"] = np.nan
    assert market_probs(row) is None
