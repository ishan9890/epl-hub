"""Score predictions from the Dixon-Coles goal model (separate from the production blend).

Run AFTER the weekly predictions exist:
    python -m pipeline.run_weekly --skip-download
    python -m pipeline.scores

    python -m pipeline.scores --dry-run     # prints everything, writes nothing

Reads web/data/match_predictor.json (the production predictions for the same fixtures).
Writes:
  web/data/score_predictions.json   shown on the site
  data/history_shadow/shadow_<first match date>.json
                                    frozen pre-match record of the goal model and of the
                                    3-member blend, so both can be scored on live rounds later

Nothing the production pipeline writes is changed.
"""

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import dixon_coles as dc
from .config import HISTORY, WEB_DATA
from .features import load_played

SHADOW = HISTORY.parent / "history_shadow"
RESCALE_TO_BLEND = True  # set by dc_reweight_check.py (its pre-registered rule)
TOP_N = 3  # how many likeliest scorelines to show
MODEL_NAME = "Dixon-Coles goal model"
DRY_RUN = "--dry-run" in sys.argv


def save_json(path, obj):
    if DRY_RUN:
        print(f"(dry run) would write {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"wrote {path}")


def archive_shadow(shadow, first):
    """Same freeze rule as predict.py: overwrite only while the round has not started."""
    path = SHADOW / f"shadow_{first}.json"
    started = pd.Timestamp.today().normalize() >= pd.Timestamp(first)

    if path.exists() and started:
        print(f"shadow archive: kept existing {path.name} (the round has already started)")
        return
    if started:
        print("WARNING: the round has already started, so this shadow archive is NOT a clean pre-match record.")
    save_json(path, shadow)


def build():
    pred_path = WEB_DATA / "match_predictor.json"
    preds = json.loads(pred_path.read_text(encoding="utf-8"))
    matches = preds.get("matches", [])
    now = datetime.now(timezone.utc).isoformat()

    out = {
        "generated_at": now,
        "predictions_generated_at": preds.get("generated_at"),
        "model": {"name": MODEL_NAME, "rescaled_to_blend": RESCALE_TO_BLEND},
        "matches": [],
    }
    if not matches:
        print("No upcoming matches in match_predictor.json; writing an empty score file.")
        save_json(WEB_DATA / "score_predictions.json", out)
        return

    played = load_played()
    homes = [m["home"] for m in matches]
    aways = [m["away"] for m in matches]
    first = min(m["date"] for m in matches)

    model = dc.fit(
        played["HomeTeam"], played["AwayTeam"], played["FTHG"], played["FTAG"], played["Date"], pd.Timestamp(first)
    )
    unseen = sorted((set(homes) | set(aways)) - set(model["teams"]))
    if unseen:
        print("WARNING: teams the goal model has never seen (they get average strengths):", unseen)

    raw = dc.predict_grids(model, homes, aways)
    p_dc = dc.outcome_probs(raw)
    p_blend = np.array([[m["probs"]["home"], m["probs"]["draw"], m["probs"]["away"]] for m in matches])
    p_blend = p_blend / p_blend.sum(axis=1, keepdims=True)

    grid = dc.rescale_to_outcomes(raw, p_blend) if RESCALE_TO_BLEND else raw
    p_blend3 = (2 * p_blend + p_dc) / 3  # (logit + xgb + dc) / 3, since blend = (logit + xgb) / 2
    p_blend3 = p_blend3 / p_blend3.sum(axis=1, keepdims=True)
    exp_home, exp_away = dc.expected_goals(grid)

    side = dc.MAX_GOALS + 1
    shadow_matches = []
    print(f"\n{'fixture':<30}{'blend H/D/A %':<16}{'goal model H/D/A %':<20}{'likeliest scores':<34}goals")
    for i, m in enumerate(matches):
        flat = grid[i].ravel()
        order = np.argsort(flat)[::-1][:TOP_N]
        tops = [{"home": int(j // side), "away": int(j % side), "p": round(float(flat[j]), 3)} for j in order]
        out["matches"].append(
            {
                "date": m["date"],
                "home": m["home"],
                "away": m["away"],
                "expected_goals": {"home": round(float(exp_home[i]), 2), "away": round(float(exp_away[i]), 2)},
                "top_scores": tops,
            }
        )
        shadow_matches.append(
            {
                "date": m["date"],
                "kickoff": m.get("kickoff"),
                "home": m["home"],
                "away": m["away"],
                "p_blend2": {k: round(float(v), 4) for k, v in zip(("home", "draw", "away"), p_blend[i], strict=True)},
                "p_dc": {k: round(float(v), 4) for k, v in zip(("home", "draw", "away"), p_dc[i], strict=True)},
                "p_blend3": {k: round(float(v), 4) for k, v in zip(("home", "draw", "away"), p_blend3[i], strict=True)},
                "grid": np.round(grid[i], 5).tolist(),
            }
        )
        label = f"{m['home']} v {m['away']}"
        pb = "/".join(f"{x * 100:.0f}" for x in p_blend[i])
        pd_ = "/".join(f"{x * 100:.0f}" for x in p_dc[i])
        ts = ", ".join(f"{t['home']}-{t['away']} ({t['p'] * 100:.0f}%)" for t in tops)
        print(f"{label:<30}{pb:<16}{pd_:<20}{ts:<34}{exp_home[i]:.1f}-{exp_away[i]:.1f}")

    gap = float(np.abs(dc.outcome_probs(grid) - p_blend).max())
    agree = float((p_dc.argmax(axis=1) == p_blend.argmax(axis=1)).mean())
    print(
        f"\ncheck: largest gap between grid outcome totals and the production blend: {gap:.4f} "
        f"({'rescaled' if RESCALE_TO_BLEND else 'raw grids, so a gap is expected'})"
    )
    print(f"check: the goal model and the production blend pick the same outcome in {agree:.0%} of these matches")

    shadow = {
        "generated_at": now,
        "model_name": MODEL_NAME,
        "settings": {
            "half_life_days": dc.HALF_LIFE_DAYS,
            "penalty": dc.PENALTY,
            "rho_bound": dc.RHO_BOUND,
            "max_goals": dc.MAX_GOALS,
        },
        "rescaled_to_blend": RESCALE_TO_BLEND,
        "grid_layout": "grid[x][y] = probability that the home side scores x and the away side y, 0 to 10 goals",
        "p_blend3_note": "(2 * p_blend2 + p_dc) / 3, using the production probabilities as stored (3 decimals)",
        "predictions_generated_at": preds.get("generated_at"),
        "matches": shadow_matches,
    }

    save_json(WEB_DATA / "score_predictions.json", out)
    archive_shadow(shadow, first)


if __name__ == "__main__":
    build()
