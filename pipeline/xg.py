"""Expected goals (xG) for every Premier League match since xG appeared in FPL.

Source: the official Fantasy Premier League (FPL) data, which publishes an Opta
expected-goals value for every player in every match. A team's xG for a match is
the sum over its players. FPL started publishing xG in gameweek 16 of 2022/23
(late December 2022); matches before that have no xG and are left out.

- Finished seasons come from the public archive of FPL data kept at
  github.com/vaastav/Fantasy-Premier-League (one `merged_gw.csv` per season).
- The current season comes straight from the FPL API, one request per finished
  gameweek, so it is up to date after every round.

Each season is saved to data/raw/xg_<season>.csv with the columns
Date, HomeTeam, AwayTeam, xg_home, xg_away (team names as football-data spells them).
Own goals are not shots, so they carry no xG.
"""

from collections import defaultdict

import pandas as pd

from .config import CURRENT, RAW, XG_SEASONS
from .fixtures_fpl import NAME_MAP, get_json

ARCHIVE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{}/gws/merged_gw.csv"
COLUMNS = ["Date", "HomeTeam", "AwayTeam", "xg_home", "xg_away"]


def season_label(season):
    """'2223' -> '2022-23', the folder name the archive uses."""
    return f"20{season[:2]}-{season[2:]}"


def team_name(fpl_name):
    return NAME_MAP.get(fpl_name, fpl_name)


def uk_date(kickoff):
    """FPL kickoff times are UTC; football-data dates are UK calendar dates."""
    when = pd.to_datetime(kickoff, utc=True).tz_convert("Europe/London")
    return when.strftime("%d/%m/%Y")


def finish(rows):
    """Common clean-up: one row per match, no matches without xG, sorted by date."""
    table = pd.DataFrame(rows, columns=["kickoff"] + COLUMNS[1:])
    # A match where neither side has any xG means xG was not recorded (2022/23 before GW16).
    table = table[(table["xg_home"] + table["xg_away"]) > 0]
    table = table.sort_values("kickoff").reset_index(drop=True)
    table.insert(0, "Date", table["kickoff"].map(uk_date))
    table[["xg_home", "xg_away"]] = table[["xg_home", "xg_away"]].round(2)
    return table[COLUMNS]


def match_xg_from_players(players):
    """Turn per-player rows (the archive's merged_gw.csv) into one xG row per match."""
    players = players.copy()
    players["was_home"] = players["was_home"].astype(str).str.lower().eq("true")
    sides = (
        players.groupby(["fixture", "was_home"])
        .agg(team=("team", "first"), xg=("expected_goals", "sum"), kickoff=("kickoff_time", "first"))
        .reset_index()
    )
    home = sides[sides["was_home"]].set_index("fixture")
    away = sides[~sides["was_home"]].set_index("fixture")
    both = home.join(away, lsuffix="_h", rsuffix="_a", how="inner")
    rows = [(r.kickoff_h, team_name(r.team_h), team_name(r.team_a), r.xg_h, r.xg_a) for r in both.itertuples()]
    return finish(rows)


def download_archive(season):
    players = pd.read_csv(ARCHIVE.format(season_label(season)), low_memory=False)
    return match_xg_from_players(players)


def sides_from_fixture_stats(fixtures):
    """(fixture id, player id) -> "h" or "a", from the bonus-points list of each finished
    fixture, which names the players of each side. It can leave out a few players."""
    side = {}
    for f in fixtures.values():
        for stat in f.get("stats") or []:
            if stat["identifier"] == "bps":
                side.update({(f["id"], e["element"]): "h" for e in stat["h"]})
                side.update({(f["id"], e["element"]): "a" for e in stat["a"]})
    return side


def download_current():
    """Current-season match xG from the FPL API.

    The gameweek "live" feed gives each player's xG for the gameweek and the fixture he
    played in, and the fixture's bonus-points list says which side he played for.
    For the few players that leaves unclear (not on the list, or two matches in a
    double gameweek), his per-match history is fetched instead.
    """
    boot = get_json("bootstrap-static/")
    names = {t["id"]: team_name(t["name"]) for t in boot["teams"]}
    fixtures = {f["id"]: f for f in get_json("fixtures/")}
    side = sides_from_fixture_stats(fixtures)
    finished = {e["id"] for e in boot["events"] if e["finished"]}

    xg = defaultdict(float)  # (fixture id, "h" or "a") -> xG
    lookups = set()  # players to look up, and the gameweeks still missing for them
    for gw in sorted(finished):
        for player in get_json(f"event/{gw}/live/")["elements"]:
            value = float(player["stats"].get("expected_goals") or 0)
            if value <= 0:
                continue
            played_in = {e["fixture"] for e in player.get("explain", [])}
            where = side.get((next(iter(played_in)), player["id"])) if len(played_in) == 1 else None
            if where is None:
                lookups.add((player["id"], gw))
            else:
                xg[(next(iter(played_in)), where)] += value

    for pid in sorted({p for p, _ in lookups}):
        for match in get_json(f"element-summary/{pid}/")["history"]:
            if (pid, match["round"]) in lookups:
                xg[(match["fixture"], "h" if match["was_home"] else "a")] += float(match["expected_goals"] or 0)

    rows = [
        (f["kickoff_time"], names[f["team_h"]], names[f["team_a"]], xg[(f["id"], "h")], xg[(f["id"], "a")])
        for f in fixtures.values()
        if f["finished"] and f["event"] in finished
    ]
    return finish(rows)


def path_for(season):
    return RAW / f"xg_{season}.csv"


def download_xg(only_current=True):
    """Save xG for the current season, and for finished seasons that are not saved yet
    (or all of them when only_current is False)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for season in XG_SEASONS:
        path = path_for(season)
        if season != CURRENT and only_current and path.exists():
            continue
        try:
            table = download_current() if season == CURRENT else download_archive(season)
            table.to_csv(path, index=False)
            print(f"saved xG {season}: {len(table)} matches")
        except Exception as err:
            print(f"COULD NOT download xG for {season}: {err}")


def load_xg():
    """All saved match xG, with a season column. Empty if nothing is saved."""
    frames = []
    for season in XG_SEASONS:
        path = path_for(season)
        if path.exists():
            table = pd.read_csv(path)
            table["season"] = season
            frames.append(table)
    if not frames:
        return pd.DataFrame(columns=COLUMNS + ["season"])
    return pd.concat(frames, ignore_index=True)


def attach_xg(played):
    """Add xg_home and xg_away to the played matches (NaN where xG is missing).

    Matches are joined on season and the two teams, which identify a league match
    uniquely and do not depend on the date (postponed games keep their pairing).
    """
    xg = load_xg()[["season", "HomeTeam", "AwayTeam", "xg_home", "xg_away"]]
    out = played.drop(columns=["xg_home", "xg_away"], errors="ignore")
    return out.merge(xg, on=["season", "HomeTeam", "AwayTeam"], how="left", validate="many_to_one")


if __name__ == "__main__":
    download_xg(only_current=False)
