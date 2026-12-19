"""Helpers that build small synthetic match tables, so tests never need data/raw."""

import pandas as pd


def make_matches(rows):
    """Build a played-matches frame from (date, home, away, home_goals, away_goals) tuples."""
    df = pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["FTR"] = [
        None if pd.isna(h) or pd.isna(a) else ("H" if h > a else "D" if h == a else "A")
        for h, a in zip(df["FTHG"], df["FTAG"], strict=True)
    ]
    df["season"] = "2627"
    # Shots are not under test here; give them plausible constant values.
    df["HS"], df["AS"], df["HST"], df["AST"] = 12, 10, 4, 3
    # Pre-match market probabilities, so tests never read odds from data/raw.
    df["mkt_home"], df["mkt_draw"], df["mkt_away"] = 0.45, 0.27, 0.28
    return df
