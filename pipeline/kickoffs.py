"""Kickoff times, used to tell which saved predictions were made before a match started.

Two sources, both turned into UTC:
- results files (E0_<season>.csv): football-data's Date and Time, in UK local time;
- upcoming fixtures (fixtures_fpl.csv): the kickoff time published by FPL.
"""

import pandas as pd

from .config import RAW, SEASONS

KEYS = ["Date", "HomeTeam", "AwayTeam"]


def kickoff_times(table):
    """Kickoff in UTC for each row of a football-data table (NaT where the time is missing)."""
    if "Time" not in table.columns:
        return pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns, UTC]")
    day = pd.to_datetime(table["Date"], dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
    local = pd.to_datetime(day + " " + table["Time"], format="%Y-%m-%d %H:%M", errors="coerce")
    return local.dt.tz_localize("Europe/London").dt.tz_convert("UTC")


def attach_kickoffs(played, seasons=None):
    """Add a kickoff column to played matches, read from the results files."""
    frames = []
    for s in SEASONS if seasons is None else seasons:
        path = RAW / f"E0_{s}.csv"
        if path.exists():
            table = pd.read_csv(path, encoding="latin-1")
            times = table[KEYS].assign(kickoff=kickoff_times(table))
            times["Date"] = pd.to_datetime(times["Date"], dayfirst=True, format="mixed")
            frames.append(times)
    if not frames:
        return played.assign(kickoff=pd.NaT)
    times = pd.concat(frames, ignore_index=True).drop_duplicates(KEYS, keep="last")
    return played.merge(times, on=KEYS, how="left", validate="many_to_one")


def load_fixture_kickoffs():
    """{(home, away): kickoff in UTC, ISO format} for the next round; empty if FPL's file has none."""
    path = RAW / "fixtures_fpl.csv"
    if not path.exists():
        return {}
    fx = pd.read_csv(path)
    if "Kickoff" not in fx.columns:
        return {}
    fx = fx.dropna(subset=["Kickoff"])
    return dict(zip(zip(fx["HomeTeam"], fx["AwayTeam"], strict=True), fx["Kickoff"], strict=True))
