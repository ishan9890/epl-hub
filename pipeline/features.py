import pandas as pd

from .config import OLD_SEASONS, RAW, SEASONS, USE_ODDS, USE_XG, WINDOW
from .elo import compute_elo
from .odds import FEATURES as ODDS_FEATURES
from .odds import attach_fixture_odds, attach_odds, is_odds_feature, load_odds
from .xg import attach_xg

STATS = ["gf", "ga", "shots", "sot", "shots_against", "points"]
XG_STATS = ["xg", "xga"]  # expected goals for and against (see xg.py)
COLS = ["Date", "season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]


def parse_dates(series):
    return pd.to_datetime(series, dayfirst=True, format="mixed")


def load_played(seasons=None):
    """All matches that have already finished, oldest first.

    seasons: football-data season codes to read; defaults to the production SEASONS.
    """
    frames = []
    for s in SEASONS if seasons is None else seasons:
        path = RAW / f"E0_{s}.csv"
        if path.exists():
            d = pd.read_csv(path)
            d["season"] = s
            frames.append(d)

    df = pd.concat(frames, ignore_index=True)
    df["Date"] = parse_dates(df["Date"])
    df = df[COLS].dropna(subset=["FTR"])
    return df.sort_values("Date").reset_index(drop=True)


def load_upcoming(days_window=4):
    """Next matchweek. Priority: manual file > FPL file > football-data fixtures."""
    manual = RAW / "fixtures_manual.csv"
    fpl = RAW / "fixtures_fpl.csv"

    if manual.exists():
        fx = pd.read_csv(manual, encoding="utf-8-sig")
        use_window = True
        print("fixtures source: fixtures_manual.csv")
    elif fpl.exists():
        fx = pd.read_csv(fpl)
        use_window = False  # FPL already gives exactly one gameweek
        print("fixtures source: FPL")
    else:
        fx = pd.read_csv(RAW / "fixtures.csv")
        fx = fx[fx["Div"] == "E0"].copy()
        use_window = True
        print("fixtures source: football-data")

    if fx.empty:
        print("No upcoming Premier League fixtures found (international break?).")
        return None

    fx["Date"] = parse_dates(fx["Date"])
    fx = fx[fx["Date"] >= pd.Timestamp.today().normalize()]
    if fx.empty:
        print("All listed fixtures are in the past. Re-download or update the fixtures file.")
        return None

    if use_window:
        first = fx["Date"].min()
        fx = fx[fx["Date"] <= first + pd.Timedelta(days=days_window)]
    return fx[["Date", "HomeTeam", "AwayTeam"]].reset_index(drop=True)


def check_team_names(upcoming, played):
    """Warn if a fixture uses a team name the results data has never seen."""
    known = set(played["HomeTeam"]) | set(played["AwayTeam"])
    names = set(upcoming["HomeTeam"]) | set(upcoming["AwayTeam"])
    unknown = names - known
    if unknown:
        print("WARNING: unknown team names:", sorted(unknown))
        print("Known names:", sorted(known))


def is_xg_feature(name):
    return any(name.endswith(f"_{s}_avg") or name == f"diff_{s}" for s in XG_STATS)


def core_features(features):
    """The features every match has. xG features are missing before Dec 2022 and odds
    can be missing for a fixture, so rows are kept or dropped on these alone; the
    models fill in anything missing."""
    return [f for f in features if not is_xg_feature(f) and not is_odds_feature(f)]


def build_features(played, upcoming=None, use_xg=USE_XG, use_odds=USE_ODDS):
    """Feature table for played (and optionally upcoming) matches.

    With use_xg, rolling expected goals for and against are added. played may already
    carry xg_home / xg_away columns (tests do this); otherwise they are read from
    data/raw/xg_*.csv.

    With use_odds, the market's pre-match home/draw/away probabilities are added
    (see odds.py). played and upcoming may already carry the mkt_* columns (tests do
    this); otherwise they are read from data/raw/E0_*.csv and data/raw/fixtures.csv.
    """
    df = played.copy()
    stats = STATS + XG_STATS if use_xg else STATS
    if use_xg and not {"xg_home", "xg_away"} <= set(df.columns):
        df = attach_xg(df)
    if use_odds and not set(ODDS_FEATURES) <= set(df.columns):
        df = attach_odds(df, load_odds())

    # THE TRICK: append upcoming fixtures as rows with no result yet
    if upcoming is not None:
        up = upcoming.copy()
        if use_odds and not set(ODDS_FEATURES) <= set(up.columns):
            up = attach_fixture_odds(up)
        up["season"] = df["season"].iloc[-1]
        df = pd.concat([df, up], ignore_index=True)

    df = df.sort_values("Date", kind="stable").reset_index(drop=True)

    # one row per team per match
    home = pd.DataFrame(
        {
            "Date": df["Date"],
            "match_id": df.index,
            "team": df["HomeTeam"],
            "is_home": 1,
            "gf": df["FTHG"],
            "ga": df["FTAG"],
            "shots": df["HS"],
            "sot": df["HST"],
            "shots_against": df["AS"],
            "xg": df.get("xg_home"),
            "xga": df.get("xg_away"),
        }
    )
    away = pd.DataFrame(
        {
            "Date": df["Date"],
            "match_id": df.index,
            "team": df["AwayTeam"],
            "is_home": 0,
            "gf": df["FTAG"],
            "ga": df["FTHG"],
            "shots": df["AS"],
            "sot": df["AST"],
            "shots_against": df["HS"],
            "xg": df.get("xg_away"),
            "xga": df.get("xg_home"),
        }
    )
    tm = pd.concat([home, away]).sort_values(["team", "Date"]).reset_index(drop=True)
    tm["points"] = ((tm["gf"] > tm["ga"]) * 3 + (tm["gf"] == tm["ga"]) * 1).where(tm["gf"].notna() & tm["ga"].notna())

    # rolling averages of each team's PREVIOUS matches
    for s in stats:
        tm[f"{s}_avg"] = tm.groupby("team")[s].transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=3).mean())
    tm["rest_days"] = tm.groupby("team")["Date"].diff().dt.days.clip(upper=14)

    # back to one row per match
    feat_cols = [f"{s}_avg" for s in stats] + ["rest_days"]
    h = tm[tm["is_home"] == 1].set_index("match_id")[feat_cols].add_prefix("home_")
    a = tm[tm["is_home"] == 0].set_index("match_id")[feat_cols].add_prefix("away_")
    data = df.join(h).join(a)
    # Elo: rating stored BEFORE each match, updated after (see elo.py)
    elo = compute_elo(df)
    aligned = (
        (elo["Date"].values == df["Date"].values).all()
        and (elo["HomeTeam"].values == df["HomeTeam"].values).all()
        and (elo["AwayTeam"].values == df["AwayTeam"].values).all()
    )
    if not aligned:
        raise ValueError("Elo rows do not line up with match rows")
    data["home_elo"] = elo["elo_home"].values
    data["away_elo"] = elo["elo_away"].values
    data["diff_elo"] = data["home_elo"] - data["away_elo"]

    # difference features: how much better is the home side?
    for s in stats:
        data[f"diff_{s}"] = data[f"home_{s}_avg"] - data[f"away_{s}_avg"]

    data["target"] = data["FTR"].map({"H": 0, "D": 1, "A": 2})
    features = [c for c in data.columns if c.startswith(("home_", "away_", "diff_"))]
    if use_odds:
        features += ODDS_FEATURES
    return data, features


def build_long_features(upcoming=None, use_odds=USE_ODDS):
    """build_features over OLD_SEASONS plus the current seasons (no xG: it starts in 2022).

    Rolling form and Elo then run from 2010/11, so the same match can have different
    feature values here than in the current-seasons table."""
    seasons = OLD_SEASONS + SEASONS
    missing = [s for s in OLD_SEASONS if not (RAW / f"E0_{s}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"missing raw seasons {missing}; run `python -m pipeline.download --old`")
    played = load_played(seasons)
    if use_odds:
        played = attach_odds(played, load_odds(seasons))
    return build_features(played, upcoming, use_xg=False, use_odds=use_odds)


def align_rows(source, rows, keys=("Date", "HomeTeam", "AwayTeam")):
    """The rows of `source` for the same matches as `rows` (by date and teams), in the order of `rows`."""
    keys = list(keys)
    look = rows[keys].merge(source[keys].reset_index(names="_row"), on=keys, how="left", validate="one_to_one")
    if look["_row"].isna().any():
        raise ValueError(f"{int(look['_row'].isna().sum())} match(es) missing from the long history")
    return source.loc[look["_row"].astype(int).to_numpy()].set_index(rows.index)
