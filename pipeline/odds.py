"""Pre-match bookmaker odds turned into outcome probabilities.

Source: the football-data.co.uk files the pipeline already downloads. Each results
file (E0_<season>.csv) and the upcoming-fixtures file (fixtures.csv) carry two
sets of 1X2 odds:

- pre-match odds (AvgH/AvgD/AvgA, B365H/...), collected by football-data on
  Friday afternoon for weekend matches and on Tuesday afternoon for midweek ones;
- closing odds (AvgCH/..., B365CH/...), the last price before kick-off.

Only the pre-match odds are used. Closing odds are not known when the weekly
predictions are made, so training on them would leak information the model can
never have for an upcoming match.

The market average (Avg*) is the primary source; Bet365 fills any gap. Pinnacle
is not used: football-data stopped publishing it part-way through 2025/26.

Odds are converted to probabilities by inverting them and dividing by their sum,
which removes the bookmaker margin (the "overround").
"""

import numpy as np
import pandas as pd

from .config import RAW, SEASONS

# BbAv* is the name the same pre-match average had up to 2018/19 (used only by experiments
# on older seasons: the production files do not contain it).
SOURCES = [("AvgH", "AvgD", "AvgA"), ("BbAvH", "BbAvD", "BbAvA"), ("B365H", "B365D", "B365A")]
FEATURES = ["mkt_home", "mkt_draw", "mkt_away"]
KEYS = ["Date", "HomeTeam", "AwayTeam"]


def is_odds_feature(name):
    return name in FEATURES


def implied_probabilities(table):
    """mkt_home, mkt_draw, mkt_away for each row of a football-data table.

    Uses the first source with all three prices; rows with no usable odds get NaN.
    """
    probs = pd.DataFrame(np.nan, index=table.index, columns=FEATURES)
    for cols in SOURCES:
        if not set(cols) <= set(table.columns):
            continue
        prices = table[list(cols)].apply(pd.to_numeric, errors="coerce")
        valid = (prices > 1).all(axis=1) & probs.isna().all(axis=1)
        inverse = 1 / prices[valid]
        probs.loc[valid, FEATURES] = inverse.div(inverse.sum(axis=1), axis=0).to_numpy()
    return probs


def _with_probabilities(table):
    out = table[KEYS].copy()
    out["Date"] = pd.to_datetime(out["Date"], dayfirst=True, format="mixed")
    return out.join(implied_probabilities(table))


def load_odds(seasons=None):
    """Pre-match implied probabilities for every finished match in data/raw."""
    frames = []
    for s in SEASONS if seasons is None else seasons:
        path = RAW / f"E0_{s}.csv"
        if path.exists():
            frames.append(_with_probabilities(pd.read_csv(path, encoding="latin-1")))
    if not frames:
        return pd.DataFrame(columns=KEYS + FEATURES)
    odds = pd.concat(frames, ignore_index=True)
    return odds.drop_duplicates(KEYS, keep="last")


def load_fixture_odds():
    """Pre-match implied probabilities for upcoming Premier League fixtures
    (football-data's fixtures.csv). Empty if the file is missing."""
    path = RAW / "fixtures.csv"
    if not path.exists():
        return pd.DataFrame(columns=KEYS + FEATURES)
    fx = pd.read_csv(path, encoding="utf-8-sig")
    fx = fx[fx["Div"] == "E0"] if "Div" in fx.columns else fx
    return _with_probabilities(fx).drop_duplicates(KEYS, keep="last")


def attach_odds(df, odds, keys=KEYS):
    """Add the odds columns to a match table by date and teams (missing -> NaN)."""
    df = df.drop(columns=[c for c in FEATURES if c in df.columns])
    odds = odds.drop_duplicates(keys, keep="last")
    return df.merge(odds[keys + FEATURES], on=keys, how="left", validate="many_to_one")


def attach_fixture_odds(upcoming):
    """Add the odds of upcoming fixtures, matched on the two teams only: a pairing is
    played once per season, and the fixture lists (FPL, football-data) can disagree
    on the date of a late kick-off. Fixtures without published odds get NaN."""
    return attach_odds(upcoming, load_fixture_odds(), keys=["HomeTeam", "AwayTeam"])


def mix_with_market(probs, market, weight):
    """weight * market + (1 - weight) * model, row by row. Rows without odds keep the model's
    probabilities."""
    probs, market = np.asarray(probs, dtype=float), np.asarray(market, dtype=float)
    has_odds = ~np.isnan(market).any(axis=1)
    out = probs.copy()
    out[has_odds] = weight * market[has_odds] + (1 - weight) * probs[has_odds]
    return out
