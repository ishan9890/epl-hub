"""Each club's Elo rating through the current season, for the Ratings tab.

    python -m pipeline.elo_history

The ratings are the ones the model uses (see elo.py): computed over every
downloaded season, so a club starts this season on the rating it carried over,
or on elo.NEW_TEAM if it is new to the data.

Writes web/data/elo_history.json.
"""

import json
from datetime import datetime, timezone

from .config import CURRENT, WEB_DATA
from .elo import compute_elo
from .features import load_played


def season_history(played, season=CURRENT):
    """One entry per club, strongest first: its starting rating and the rating after every match."""
    matches = played.sort_values("Date", kind="stable").reset_index(drop=True)
    # compute_elo keeps the row order of an already sorted table, so the columns line up
    rated = matches.join(compute_elo(matches).drop(columns=["Date", "HomeTeam", "AwayTeam"]))
    current = rated[rated["season"] == season]

    clubs = {}
    for r in current.itertuples():
        hg, ag = int(r.FTHG), int(r.FTAG)
        sides = (
            (r.HomeTeam, r.AwayTeam, "H", hg, ag, r.elo_home, r.elo_home_after),
            (r.AwayTeam, r.HomeTeam, "A", ag, hg, r.elo_away, r.elo_away_after),
        )
        for team, opponent, venue, gf, ga, before, after in sides:
            club = clubs.setdefault(team, {"team": team, "start": round(before, 1), "rating": None, "matches": []})
            club["rating"] = round(after, 1)
            club["matches"].append(
                {
                    "date": r.Date.strftime("%Y-%m-%d"),
                    "opponent": opponent,
                    "venue": venue,
                    "gf": gf,
                    "ga": ga,
                    "rating": round(after, 1),
                }
            )
    return sorted(clubs.values(), key=lambda c: (-c["rating"], c["team"]))


def build_elo_history():
    played = load_played()
    clubs = season_history(played)
    if not clubs:
        raise SystemExit(f"No results for season {CURRENT} yet; no ratings to chart.")

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "season": CURRENT,
        "results_up_to": max(c["matches"][-1]["date"] for c in clubs),
        "clubs": clubs,
    }
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "elo_history.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote Elo history for {len(clubs)} clubs, results up to {out['results_up_to']}")
    return out


if __name__ == "__main__":
    build_elo_history()
