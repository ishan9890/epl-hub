"""Projected final league table: simulate the rest of the season many times.

    python -m pipeline.season             # writes the projection and archives it
    python -m pipeline.season --dry-run   # prints everything, writes nothing

How it works:
- The remaining fixtures are every home/away pairing of this season's 20 clubs
  that has not been played yet (each club meets every other club home and away).
- The Dixon-Coles goal model, fitted on all results so far, gives a probability
  for every scoreline of every remaining match. (The production blend cannot be
  used here: its form features only exist for the next round, not for matches
  weeks away.)
- The season is played out N_SIMS times by drawing a scoreline for each match.
  Clubs are ranked by points, then goal difference, then goals scored, then at
  random (head-to-head is ignored). Team strengths stay fixed within a run.

Writes:
  web/data/season_projection.json                 the latest projection, shown on the site
  web/data/season_history/projection_<date>.json  one per week, keyed by the date of the
                                                  last played match it includes
  web/data/season_history/index.json              list of archived projections, newest first

Re-running with the same results overwrites that week's archive file with
identical inputs; a new archive appears once new results are in.
"""

import json
import sys
from datetime import datetime, timezone

import numpy as np

from . import dixon_coles as dc
from .config import CURRENT, WEB_DATA
from .features import load_played

N_SIMS = 20_000
SEED = 20261218  # fixed, so the same inputs always give the same projection
RELEGATED = 3
CHAMPIONS_LEAGUE = 5  # Champions League places: four plus England's extra European Performance Spot
MODEL_NAME = "Dixon-Coles goal model"
HISTORY_DIR = WEB_DATA / "season_history"
DRY_RUN = "--dry-run" in sys.argv


def current_standings(season):
    """Points, goals for and against, and games played so far for every club."""
    teams = sorted(set(season["HomeTeam"]) | set(season["AwayTeam"]))
    rows = {t: {"played": 0, "points": 0, "gf": 0, "ga": 0} for t in teams}
    for r in season.itertuples():
        h, a, hg, ag = r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG)
        for team, gf, ga in ((h, hg, ag), (a, ag, hg)):
            rows[team]["played"] += 1
            rows[team]["gf"] += gf
            rows[team]["ga"] += ga
            rows[team]["points"] += 3 if gf > ga else 1 if gf == ga else 0
    return teams, rows


def remaining_fixtures(season, teams):
    """Every home/away pairing of the season's clubs that has not been played yet."""
    played = set(zip(season["HomeTeam"], season["AwayTeam"], strict=True))
    return [(h, a) for h in teams for a in teams if h != a and (h, a) not in played]


def simulate(teams, standings, fixtures, grids, n_sims=N_SIMS, seed=SEED):
    """Play the remaining fixtures n_sims times.

    grids has shape (len(fixtures), G, G): grids[m, x, y] = P(home x goals, away y goals).
    Returns (points, positions), each of shape (n_sims, len(teams)); position 1 = champions.
    """
    rng = np.random.default_rng(seed)
    index = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    side = grids.shape[1] if len(fixtures) else dc.MAX_GOALS + 1

    points = np.tile([standings[t]["points"] for t in teams], (n_sims, 1)).astype(float)
    gf = np.tile([standings[t]["gf"] for t in teams], (n_sims, 1)).astype(float)
    ga = np.tile([standings[t]["ga"] for t in teams], (n_sims, 1)).astype(float)

    for m, (home, away) in enumerate(fixtures):
        cdf = np.cumsum(grids[m].ravel())
        cell = np.searchsorted(cdf, rng.random(n_sims) * cdf[-1], side="right")
        cell = np.minimum(cell, cdf.size - 1)
        hg, ag = cell // side, cell % side
        h, a = index[home], index[away]
        gf[:, h] += hg
        ga[:, h] += ag
        gf[:, a] += ag
        ga[:, a] += hg
        points[:, h] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        points[:, a] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))

    # rank by points, then goal difference, then goals scored, then at random
    tiebreak = rng.random((n_sims, n_teams))
    order = np.lexsort((tiebreak, gf, gf - ga, points), axis=1)[:, ::-1]
    positions = np.empty_like(order)
    rows = np.arange(n_sims)[:, None]
    positions[rows, order] = np.arange(1, n_teams + 1)
    return points, positions


def summarise(teams, standings, points, positions):
    n_teams = len(teams)
    out = []
    for i, team in enumerate(teams):
        pos = positions[:, i]
        dist = np.bincount(pos, minlength=n_teams + 1)[1:] / len(pos)
        s = standings[team]
        out.append(
            {
                "team": team,
                "played": s["played"],
                "points": s["points"],
                "gd": s["gf"] - s["ga"],
                "expected_points": round(float(points[:, i].mean()), 1),
                "points_range": [int(np.percentile(points[:, i], 10)), int(np.percentile(points[:, i], 90))],
                "expected_position": round(float(pos.mean()), 2),
                "p_title": round(float(dist[0]), 4),
                "p_champions_league": round(float(dist[:CHAMPIONS_LEAGUE].sum()), 4),
                "p_relegation": round(float(dist[n_teams - RELEGATED :].sum()), 4),
                "position_probs": [round(float(p), 4) for p in dist],
            }
        )
    out.sort(key=lambda r: (r["expected_position"], -r["expected_points"]))
    for rank, row in enumerate(out, start=1):
        row["projected_pos"] = rank
    return out


def build_projection(n_sims=N_SIMS):
    played = load_played()
    season = played[played["season"] == CURRENT]
    if season.empty:
        raise SystemExit(f"No results for season {CURRENT} yet; nothing to project.")

    teams, standings = current_standings(season)
    fixtures = remaining_fixtures(season, teams)
    last_played = season["Date"].max()

    model = dc.fit(played["HomeTeam"], played["AwayTeam"], played["FTHG"], played["FTAG"], played["Date"], last_played)
    grids = dc.predict_grids(model, [h for h, _ in fixtures], [a for _, a in fixtures]) if fixtures else None
    points, positions = simulate(teams, standings, fixtures, grids, n_sims=n_sims)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "season": CURRENT,
        "results_up_to": last_played.strftime("%Y-%m-%d"),
        "matches_played": int(len(season)),
        "matches_remaining": len(fixtures),
        "simulations": n_sims,
        "model": {"name": MODEL_NAME, "seed": SEED},
        "zones": {"top": CHAMPIONS_LEAGUE, "relegated": RELEGATED},
        "rows": summarise(teams, standings, points, positions),
    }


def save_json(path, obj):
    if DRY_RUN:
        print(f"(dry run) would write {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"wrote {path}")


def update_index(history_dir, projection):
    """Rebuild index.json from the archive files, newest first."""
    entries = []
    for path in sorted(history_dir.glob("projection_*.json"), reverse=True):
        p = json.loads(path.read_text(encoding="utf-8"))
        entries.append(
            {
                "file": f"season_history/{path.name}",
                "results_up_to": p["results_up_to"],
                "matches_played": p["matches_played"],
                "generated_at": p["generated_at"],
            }
        )
    return {"season": projection["season"], "projections": entries}


def build_season_projection():
    projection = build_projection()

    print(f"\nprojected final table, season {projection['season']}, results up to {projection['results_up_to']}")
    print(f"({projection['matches_played']} played, {projection['matches_remaining']} left, {N_SIMS:,} simulations)")
    print(f"{'#':>3} {'team':<16}{'now':>5}{'exp pts':>9}{'range':>10}{'title':>8}{'top 5':>8}{'down':>8}")
    for r in projection["rows"]:
        rng = f"{r['points_range'][0]}-{r['points_range'][1]}"
        print(
            f"{r['projected_pos']:>3} {r['team']:<16}{r['points']:>5}{r['expected_points']:>9.1f}{rng:>10}"
            f"{r['p_title'] * 100:>7.1f}%{r['p_champions_league'] * 100:>7.1f}%{r['p_relegation'] * 100:>7.1f}%"
        )

    save_json(WEB_DATA / "season_projection.json", projection)
    save_json(HISTORY_DIR / f"projection_{projection['results_up_to']}.json", projection)
    if not DRY_RUN:
        save_json(HISTORY_DIR / "index.json", update_index(HISTORY_DIR, projection))
    return projection


if __name__ == "__main__":
    build_season_projection()
