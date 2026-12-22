from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
WEB_DATA = ROOT / "web" / "data"
HISTORY = ROOT / "data" / "history"

SEASONS = ["2021", "2122", "2223", "2324", "2425", "2526", "2627"]
# Older seasons, used only by the experiment in pipeline/seasons_check.py
OLD_SEASONS = ["1011", "1112", "1213", "1314", "1415", "1516", "1617", "1718", "1819", "1920"]
CURRENT = "2627"
WINDOW = 5  # rolling form window (matches)

# Seasons with expected-goals data (FPL publishes xG from Dec 2022, see xg.py)
XG_SEASONS = ["2223", "2324", "2425", "2526", "2627"]
USE_XG = False  # add rolling xG features to the production model

# Pre-match bookmaker odds as features (see odds.py; adopted after odds_check.py, Dec 2026)
USE_ODDS = True
