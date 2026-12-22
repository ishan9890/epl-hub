import pandas as pd

from .config import CURRENT, LOGIT_OLD_SEASONS, OLD_SEASONS, RAW, SEASONS
from .fixtures_fpl import download_fpl_fixtures
from .xg import download_xg

BASE = "https://www.football-data.co.uk/mmz4281/{}/E0.csv"
FIXTURES = "https://www.football-data.co.uk/fixtures.csv"


def read_football_csv(url):
    """Download a CSV and clean up encoding problems."""
    try:
        table = pd.read_csv(url, encoding="utf-8-sig")  # utf-8-sig removes the BOM
    except UnicodeDecodeError:
        table = pd.read_csv(url, encoding="latin-1")
    # safety net: strip any leftover junk or spaces from column names
    table.columns = table.columns.str.replace("ï»¿", "", regex=False).str.replace("\ufeff", "", regex=False).str.strip()
    return table


def download(only_current=True, include_old=None):
    """Download results, fixtures and xG into data/raw.

    include_old: True also fetches OLD_SEASONS, False never does. None (the default)
    follows LOGIT_OLD_SEASONS: every old season on a full download, otherwise only
    the ones not on disk yet (they no longer change).
    """
    RAW.mkdir(parents=True, exist_ok=True)
    if include_old is None and LOGIT_OLD_SEASONS:
        old = [s for s in OLD_SEASONS if not only_current or not (RAW / f"E0_{s}.csv").exists()]
    else:
        old = OLD_SEASONS if include_old else []
    seasons = old + ([CURRENT] if only_current else SEASONS)

    for s in seasons:
        try:
            table = read_football_csv(BASE.format(s))
            table.to_csv(RAW / f"E0_{s}.csv", index=False)
            print(f"saved season {s}: {len(table)} matches")
        except Exception as err:
            print(f"COULD NOT download season {s}: {err}")

    # Upcoming fixtures with their pre-match odds (see odds.py)
    try:
        read_football_csv(FIXTURES).to_csv(RAW / "fixtures.csv", index=False)
        print("saved football-data fixtures and pre-match odds")
    except Exception as err:
        print(f"COULD NOT download football-data fixtures: {err}")

    try:
        download_xg(only_current=only_current)
    except Exception as err:
        print(f"COULD NOT download xG: {err}")

    try:
        download_fpl_fixtures()
    except Exception as err:
        print(f"COULD NOT download FPL fixtures: {err}")


if __name__ == "__main__":
    import sys

    download(only_current=False, include_old=True if "--old" in sys.argv else None)
