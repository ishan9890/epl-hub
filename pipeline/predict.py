import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from .config import HISTORY, MODELS, WEB_DATA
from .features import (
    align_rows,
    build_features,
    build_long_features,
    check_team_names,
    is_xg_feature,
    load_played,
    load_upcoming,
)
from .kickoffs import load_fixture_kickoffs
from .models import blend_proba
from .odds import FEATURES as ODDS_FEATURES
from .odds import attach_fixture_odds, is_odds_feature

LABELS = ["home", "draw", "away"]


def market_probs(row):
    """The bookmakers' margin-free probabilities for one fixture, or None if not published yet."""
    p = [float(row[c]) for c in ODDS_FEATURES]
    return None if any(np.isnan(p)) else {k: round(v, 3) for k, v in zip(LABELS, p, strict=True)}


def write_json(out):
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    path = WEB_DATA / "match_predictor.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return path


def archive_snapshot(out):
    """Keep a pre-match copy of each round's predictions in data/history/."""
    if not out["matches"]:
        return

    first = min(m["date"] for m in out["matches"])
    path = HISTORY / f"pred_{first}.json"
    started = pd.Timestamp.today().normalize() >= pd.Timestamp(first)

    if path.exists() and started:
        print(f"archive: kept existing {path.name} (the round has already started)")
        return
    if started:
        print("WARNING: the round has already started, so this snapshot may be partial.")

    HISTORY.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"archived predictions to {path}")


def predict_next_matchweek():
    bundle = joblib.load(MODELS / "match_model.joblib")
    members, features = bundle["members"], bundle["features"]
    odds_features = [f for f in features if is_odds_feature(f)]
    metrics = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))

    played = load_played()
    upcoming = load_upcoming()

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": metrics,
        "message": "",
        "matches": [],
    }

    if upcoming is None:
        out["message"] = (
            "No upcoming Premier League fixtures were found yet. "
            "The next round's predictions will appear after the next update."
        )
        path = write_json(out)
        print("no fixtures; wrote an empty page file:", path)
        return

    check_team_names(upcoming, played)
    print(upcoming)

    # build the same features the saved model was trained on
    data, _ = build_features(
        played,
        upcoming,
        use_xg=any(is_xg_feature(f) for f in features),
        use_odds=bool(odds_features),
    )
    rows = data[data["FTR"].isna()]
    # the logistic regression member may have learned on the longer history: give it that
    # history's features for the same fixtures
    long_rows = rows
    if bundle.get("logit_long_history"):
        long_data, _ = build_long_features(upcoming, use_odds=bool(odds_features))
        long_rows = align_rows(long_data[long_data["FTR"].isna()], rows)
    if not set(ODDS_FEATURES) <= set(rows.columns):  # the market is shown even if the model does not use it
        rows = attach_fixture_odds(rows).set_index(rows.index)
    core = [f for f in features if not is_odds_feature(f)]
    missing = int(rows[core].isna().any(axis=1).sum())
    if missing:
        print(f"WARNING: {missing} fixture(s) have missing features (too little history).")

    # Fixtures whose odds are not published yet use the saved blend without odds.
    has_odds = rows[odds_features].notna().all(axis=1).to_numpy() if odds_features else np.zeros(len(rows), bool)
    probs = np.zeros((len(rows), 3))
    if has_odds.any():
        probs[has_odds] = blend_proba(members, rows.loc[has_odds, features], long_rows.loc[has_odds, features])
    if (~has_odds).any():
        fallback = bundle.get("fallback", {"members": members, "features": features})
        cols = fallback["features"]
        probs[~has_odds] = blend_proba(fallback["members"], rows.loc[~has_odds, cols], long_rows.loc[~has_odds, cols])
        if odds_features:
            print(
                f"WARNING: {int((~has_odds).sum())} fixture(s) have no bookmaker odds yet; used the blend without odds."
            )
    if odds_features:
        print(f"odds: {int(has_odds.sum())} of {len(rows)} fixtures predicted with bookmaker odds")

    kickoffs = load_fixture_kickoffs()
    for (_, r), p, used_odds in zip(rows.iterrows(), probs, has_odds, strict=True):
        out["matches"].append(
            {
                "date": r["Date"].strftime("%Y-%m-%d"),
                "kickoff": kickoffs.get((r["HomeTeam"], r["AwayTeam"])),
                "home": r["HomeTeam"],
                "away": r["AwayTeam"],
                "probs": {k: round(float(v), 3) for k, v in zip(LABELS, p, strict=True)},
                "pick": LABELS[int(p.argmax())],
                "uses_odds": bool(used_odds),
                "market": market_probs(r),
            }
        )

    path = write_json(out)
    archive_snapshot(out)
    print(f"wrote {len(out['matches'])} predictions to {path}")


if __name__ == "__main__":
    predict_next_matchweek()
