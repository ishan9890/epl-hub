import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import CURRENT, HISTORY, WEB_DATA
from .features import load_played
from .kickoffs import attach_kickoffs
from .odds import FEATURES as ODDS_FEATURES
from .odds import attach_odds, load_odds

LABELS = ["home", "draw", "away"]
RESULT_NAME = {"H": "home", "D": "draw", "A": "away"}
MIN_P = 1e-6  # stops log(0) from blowing up
SAME_MATCH_DAYS = 3  # a match moved by more than this is a new fixture, predicted again


def market_for(row):
    """The bookmakers' pre-match probabilities for one prediction, or None.

    Uses the ones saved with the prediction. Rounds archived before those were saved fall
    back to the pre-match (never closing) odds in the results file, once the match is played.
    """
    saved = getattr(row, "market", None)
    if isinstance(saved, dict):
        return {k: float(saved[k]) for k in LABELS}
    p = [getattr(row, c, None) for c in ODDS_FEATURES]
    return None if any(pd.isna(x) for x in p) else {k: round(float(x), 3) for k, x in zip(LABELS, p, strict=True)}


def log_loss_of(probs, actual):
    return -math.log(max(probs[actual], MIN_P))


def date_label(first, last):
    """Short, readable round label: "12 Dec 2026", "12 to 14 Dec 2026", "30 Nov to 2 Dec 2026"."""
    end = f"{last.day} {last:%b %Y}"
    if first.date() == last.date():
        return end
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day} to {end}"
    if first.year == last.year:
        return f"{first.day} {first:%b} to {end}"
    return f"{first.day} {first:%b %Y} to {end}"


def load_snapshots(history_dir):
    rows = []
    for path in sorted(Path(history_dir).glob("pred_*.json")):
        snap = json.loads(path.read_text(encoding="utf-8"))
        for m in snap.get("matches", []):
            rows.append(
                {
                    "snapshot": path.stem,
                    "generated_at": snap["generated_at"],
                    "saved_kickoff": m.get("kickoff"),
                    "date": pd.to_datetime(m["date"]),
                    "home": m["home"],
                    "away": m["away"],
                    "p_home": float(m["probs"]["home"]),
                    "p_draw": float(m["probs"]["draw"]),
                    "p_away": float(m["probs"]["away"]),
                    "pick": m["pick"],
                    "market": m.get("market"),
                    "model_name": snap.get("model", {}).get("model_name", "XGBoost (original)"),
                }
            )
    return pd.DataFrame(rows)


def attach_results(preds, played):
    """Find the real result for each prediction (same teams, within SAME_MATCH_DAYS)."""
    preds = preds.reset_index(drop=True)
    preds["pid"] = preds.index

    extra = [c for c in [*ODDS_FEATURES, "kickoff"] if c in played.columns]
    res = played[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"] + extra].rename(
        columns={"Date": "result_date", "HomeTeam": "home", "AwayTeam": "away"}
    )
    cand = preds[["pid", "home", "away", "date"]].merge(res, on=["home", "away"], how="inner")
    cand = cand[(cand["result_date"] - cand["date"]).abs().dt.days <= SAME_MATCH_DAYS]
    cand = cand.drop_duplicates("pid")[["pid", "FTHG", "FTAG", "FTR"] + extra]
    return preds.merge(cand, on="pid", how="left")


def made_before_kickoff(rows):
    """Which predictions were saved before kickoff: True, False, or None if that is not known.

    Uses the real kickoff from the results file, or the scheduled one saved with the newest
    prediction while the result is not in yet. With neither, only predictions from an earlier
    day are certain.
    """
    made = pd.to_datetime(rows["generated_at"], utc=True, format="ISO8601")
    known = [*rows.get("kickoff", pd.Series(dtype=object)).dropna(), *rows["saved_kickoff"].dropna()[::-1]]
    if known:
        return list(made < pd.Timestamp(known[0]))
    return [True if early else None for early in made < rows["date"].dt.tz_localize("UTC")]


def one_prediction_per_match(preds):
    """Count each match once, in the round that first predicted it.

    A weekly run after a round has started saves the remaining matches again, as a second
    archive. For each match this keeps the last prediction made before kickoff and files it
    under the first archive that contains the match. Archives themselves are never changed.

    preds: predictions with their results attached (see attach_results).
    """
    keep = []
    ordered = preds.sort_values("generated_at", key=lambda s: pd.to_datetime(s, utc=True, format="ISO8601"))
    for (home, away), pair in ordered.groupby(["home", "away"], sort=False):
        while not pair.empty:
            same = (pair["date"] - pair["date"].iloc[0]).abs().dt.days <= SAME_MATCH_DAYS
            rows, pair = pair[same], pair[~same]
            before = made_before_kickoff(rows)
            if True in before:
                chosen = len(before) - 1 - before[::-1].index(True)
            elif None in before:
                chosen = before.index(None)
            else:
                print(f"WARNING: {home} v {away} was only predicted after kickoff, so it is not counted.")
                continue
            keep.append(rows.iloc[[chosen]].assign(snapshot=rows["snapshot"].iloc[0]))
    return pd.concat(keep).sort_index() if keep else preds.iloc[:0]


def score_rounds(preds, played):
    """Score every saved round. Returns (rounds, summary)."""
    tot = {"n": 0, "correct": 0, "ll": 0.0, "b_correct": 0, "b_ll": 0.0, "pending": 0}
    versus = {"n": 0, "model_correct": 0, "market_correct": 0, "model_ll": 0.0, "market_ll": 0.0}
    draw_stats = {}  # model_name -> [matches played, sum of predicted draw probability, actual draws]
    rounds = []

    for snap, grp in preds.groupby("snapshot", sort=True):
        first, last = grp["date"].min(), grp["date"].max()

        # baseline = historical rates from matches BEFORE this round
        before = played[played["Date"] < first]["FTR"].map(RESULT_NAME)
        rates = before.value_counts(normalize=True)
        base = {k: float(rates.get(k, 1 / 3)) for k in LABELS}
        base_pick = max(base, key=base.get)

        matches = []
        n = correct = b_correct = 0
        ll = b_ll = 0.0
        market_losses = []

        for r in grp.sort_values("date").itertuples():
            probs = {"home": r.p_home, "draw": r.p_draw, "away": r.p_away}
            m = {
                "date": r.date.strftime("%Y-%m-%d"),
                "home": r.home,
                "away": r.away,
                "probs": probs,
                "pick": r.pick,
                "market": market_for(r),
                "result": None,
                "score": None,
                "correct": None,
                "log_loss": None,
            }
            if isinstance(r.FTR, str):
                actual = RESULT_NAME[r.FTR]
                loss = log_loss_of(probs, actual)
                m.update(
                    result=actual,
                    score=f"{int(r.FTHG)}-{int(r.FTAG)}",
                    correct=(r.pick == actual),
                    log_loss=round(loss, 3),
                )
                n += 1
                correct += int(r.pick == actual)
                ll += loss
                b_correct += int(base_pick == actual)
                b_ll += log_loss_of(base, actual)
                if m["market"]:
                    market = m["market"]
                    market_losses.append(log_loss_of(market, actual))
                    versus["n"] += 1
                    versus["model_correct"] += int(r.pick == actual)
                    versus["market_correct"] += int(max(market, key=market.get) == actual)
                    versus["model_ll"] += loss
                    versus["market_ll"] += market_losses[-1]
                d = draw_stats.setdefault(r.model_name, [0, 0.0, 0])
                d[0] += 1
                d[1] += probs["draw"]
                d[2] += int(actual == "draw")
            matches.append(m)

        pending = len(matches) - n
        rounds.append(
            {
                "snapshot": snap,
                "has_predictions": True,
                "model_name": ", then ".join(grp["model_name"].unique()),
                "first_date": first.strftime("%Y-%m-%d"),
                "label": date_label(first, last),
                "matches": matches,
                "played": n,
                "pending": pending,
                "correct": correct,
                "log_loss": round(ll / n, 3) if n else None,
                "baseline_log_loss": round(b_ll / n, 3) if n else None,
                # only when every played match has odds, so it covers the same matches as log_loss
                "market_log_loss": round(sum(market_losses) / n, 3) if n and len(market_losses) == n else None,
            }
        )
        tot["n"] += n
        tot["correct"] += correct
        tot["ll"] += ll
        tot["b_correct"] += b_correct
        tot["b_ll"] += b_ll
        tot["pending"] += pending

    n = tot["n"]
    summary = {"rounds": len(rounds), "matches_played": n, "matches_pending": tot["pending"]}
    if n:
        acc = tot["correct"] / n
        summary.update(
            accuracy=round(acc, 3),
            accuracy_se=round(math.sqrt(acc * (1 - acc) / n), 3),
            log_loss=round(tot["ll"] / n, 3),
            baseline_accuracy=round(tot["b_correct"] / n, 3),
            baseline_log_loss=round(tot["b_ll"] / n, 3),
        )
        summary.update(
            draw_n=n,
            draw_predicted_mean=round(sum(d[1] for d in draw_stats.values()) / n, 3),
            draw_actual_share=round(sum(d[2] for d in draw_stats.values()) / n, 3),
            draws_by_model=[
                {
                    "model_name": name,
                    "n": d[0],
                    "draws": d[2],
                    "draw_predicted_mean": round(d[1] / d[0], 3),
                    "draw_actual_share": round(d[2] / d[0], 3),
                }
                for name, d in draw_stats.items()
            ],
        )
    v = versus["n"]
    if v:  # both sides are scored on exactly the same matches
        summary["market"] = {
            "n": v,
            "model_accuracy": round(versus["model_correct"] / v, 3),
            "market_accuracy": round(versus["market_correct"] / v, 3),
            "model_log_loss": round(versus["model_ll"] / v, 3),
            "market_log_loss": round(versus["market_ll"] / v, 3),
        }
    return rounds, summary


def split_into_rounds(df):
    """Group matches into rounds: a new round starts when a team would play twice."""
    rounds, current, seen = [], [], set()
    for row in df.sort_values("Date", kind="stable").itertuples():
        teams = {row.HomeTeam, row.AwayTeam}
        if seen & teams:
            rounds.append(current)
            current, seen = [], set()
        current.append(row)
        seen |= teams
    if current:
        rounds.append(current)
    return rounds


def results_only_rounds(played, covered_pairs):
    """This season's earlier rounds: real scores, no predictions."""
    season = played[played["season"] == CURRENT]
    out = []
    for rnd in split_into_rounds(season):
        pairs = {(r.HomeTeam, r.AwayTeam) for r in rnd}
        if pairs & covered_pairs:
            continue  # this round has saved predictions, shown separately
        dates = [r.Date for r in rnd]
        first, last = min(dates), max(dates)
        out.append(
            {
                "snapshot": None,
                "has_predictions": False,
                "first_date": first.strftime("%Y-%m-%d"),
                "label": date_label(first, last),
                "matches": [
                    {
                        "date": r.Date.strftime("%Y-%m-%d"),
                        "home": r.HomeTeam,
                        "away": r.AwayTeam,
                        "score": f"{int(r.FTHG)}-{int(r.FTAG)}",
                        "result": RESULT_NAME[r.FTR],
                    }
                    for r in sorted(rnd, key=lambda r: r.Date)
                ],
            }
        )
    return out


def save(out, out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")


def build_tracker(history_dir=HISTORY, out_file=None):
    out_file = out_file or (WEB_DATA / "tracker.json")
    Path(history_dir).mkdir(parents=True, exist_ok=True)
    played = attach_kickoffs(attach_odds(load_played(), load_odds()))

    predicted, covered = [], set()
    summary = {"rounds": 0, "matches_played": 0, "matches_pending": 0}

    preds = load_snapshots(history_dir)
    if not preds.empty:
        preds = one_prediction_per_match(attach_results(preds, played))
        covered = set(zip(preds["home"], preds["away"], strict=True))
        predicted, summary = score_rounds(preds, played)

    earlier = results_only_rounds(played, covered)
    rounds = sorted(predicted + earlier, key=lambda r: r["first_date"], reverse=True)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "message": "" if rounds else "No results yet.",
        "tracking_started": min((r["first_date"] for r in predicted), default=None),
        "summary": summary,
        "rounds": rounds,
    }
    save(out, out_file)
    print(f"tracker: {len(predicted)} predicted round(s), {len(earlier)} results-only round(s)")
    print("tracker summary:", json.dumps(summary))
    return out


if __name__ == "__main__":
    build_tracker()
