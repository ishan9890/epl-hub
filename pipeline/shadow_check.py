"""Live scoring of the shadow models. Read-only: prints only, writes nothing.

Reads the frozen pre-match records in data/history_shadow/, attaches the real results,
keeps one record per match (the last one made before kickoff, as in tracker.py)
and compares the production blend (p_blend2) with the shadow 3-member blend (p_blend3).

PROMOTION RULE (written 30 Nov 2026, before any shadow round had been scored):
No promotion before 380 live matches have been scored for both models. Then promote
only if the paired log-loss gain of the 3-member blend over production is more than
2 standard errors AND the 3-member blend is better in at least 3 of 4 roughly equal
blocks (in date order). Promoting is a model change: the tracker starts a new
model name from that date and nothing already archived is rewritten.

Until 380 matches, every number below is for information and decides nothing.

Usage (project root, venv active):
    python -m pipeline.shadow_check
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from . import dixon_coles as dc
from .config import HISTORY
from .features import load_played
from .kickoffs import attach_kickoffs
from .tracker import attach_results, one_prediction_per_match

SHADOW = HISTORY.parent / "history_shadow"
MIN_MATCHES = 380  # live matches needed before the rule applies
N_BLOCKS = 4  # roughly equal blocks, in date order
Z = 2.0  # standard errors required
OUTCOME = {"H": 0, "D": 1, "A": 2}
KEYS = ("home", "draw", "away")


def load_shadow(shadow_dir=SHADOW):
    """One row per recorded match, plus the scoreline grids in the same order."""
    rows, grids = [], []
    for path in sorted(Path(shadow_dir).glob("shadow_*.json")):
        snap = json.loads(path.read_text(encoding="utf-8"))
        for m in snap.get("matches", []):
            row = {
                "snapshot": path.stem,
                "generated_at": snap["generated_at"],
                "saved_kickoff": m.get("kickoff"),
                "date": pd.to_datetime(m["date"]),
                "home": m["home"],
                "away": m["away"],
            }
            row.update({f"b2_{k}": m["p_blend2"][k] for k in KEYS})
            row.update({f"b3_{k}": m["p_blend3"][k] for k in KEYS})
            rows.append(row)
            grids.append(np.asarray(m["grid"], dtype=float))
    return pd.DataFrame(rows), np.asarray(grids)


def outcome_loss(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, None))


def paired(d):
    """Mean and standard error of per-match differences (negative = first model better)."""
    diff = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return diff, se


def main():
    preds, grids = load_shadow()
    if preds.empty:
        print(f"No shadow archives found in {SHADOW}.")
        return

    played = attach_kickoffs(load_played())
    df = one_prediction_per_match(attach_results(preds, played))
    done = df[df["FTR"].isin(list(OUTCOME))].sort_values("date", kind="stable")
    print(f"{len(df)} shadow matches recorded, {len(done)} played, {len(df) - len(done)} not played yet")
    if done.empty:
        print("Nothing to score yet.")
        return

    n = len(done)
    y = done["FTR"].map(OUTCOME).to_numpy()
    p2 = done[[f"b2_{k}" for k in KEYS]].to_numpy()
    p3 = done[[f"b3_{k}" for k in KEYS]].to_numpy()
    loss2 = outcome_loss(p2, y)
    loss3 = outcome_loss(p3, y)
    d = loss3 - loss2

    print("\nPER ROUND (log loss, lower is better)")
    print(f"{'round':<24}{'played':>7}{'production':>12}{'3-member':>10}{'diff':>9}")
    for snap in done["snapshot"].unique():
        sel = (done["snapshot"] == snap).to_numpy()
        print(
            f"{snap:<24}{int(sel.sum()):>7}{loss2[sel].mean():>12.3f}{loss3[sel].mean():>10.3f}{d[sel].mean():>+9.3f}"
        )

    diff, se = paired(d)
    acc2 = float((p2.argmax(axis=1) == y).mean())
    acc3 = float((p3.argmax(axis=1) == y).mean())
    print(f"\nOVERALL over {n} live matches")
    print(f"production blend   log loss {loss2.mean():.4f}   accuracy {acc2:.3f}")
    print(f"3-member blend     log loss {loss3.mean():.4f}   accuracy {acc3:.3f}")
    print(f"paired diff (3-member minus production): {diff:+.4f}  (2 SE = {2 * se:.4f})")

    block_means = []
    if n >= N_BLOCKS:
        block_means = [float(d[idx].mean()) for idx in np.array_split(np.arange(n), N_BLOCKS)]
        print("per block (date order): " + "  ".join(f"{v:+.4f}" for v in block_means))
    better = sum(1 for v in block_means if v < 0)

    print("\nPROMOTION RULE")
    if n < MIN_MATCHES:
        print(f"NOT YET APPLICABLE: {n} of {MIN_MATCHES} matches. Numbers above are for information only.")
    else:
        ok = diff < -Z * se and better >= 3
        print(f"gain larger than {Z:.0f} SE: {diff < -Z * se};  blocks better: {better} of {N_BLOCKS} (need 3)")
        print(
            "RESULT: "
            + (
                "MEETS THE RULE (promotion candidate, a deliberate model change)"
                if ok
                else "DOES NOT MEET THE RULE (production stays)"
            )
        )

    # ---- score predictions (information only) ----
    hg = done["FTHG"].astype(int).to_numpy()
    ag = done["FTAG"].astype(int).to_numpy()
    idx = done["pid"].to_numpy()
    gx = np.minimum(hg, dc.MAX_GOALS)
    gy = np.minimum(ag, dc.MAX_GOALS)
    dc_loss = -np.log(np.clip(grids[idx, gx, gy], 1e-12, None))

    base_loss = np.empty(n)
    for snap, pos in done.reset_index(drop=True).groupby("snapshot").indices.items():
        first = df.loc[df["snapshot"] == snap, "date"].min()
        before = played[played["Date"] < first]
        mean_h, mean_a = before["FTHG"].mean(), before["FTAG"].mean()
        base_loss[pos] = -(poisson.logpmf(hg[pos], mean_h) + poisson.logpmf(ag[pos], mean_a))

    sdiff, sse = paired(dc_loss - base_loss)
    print("\nSCORES (information only): exact-scoreline log loss as shown on the site")
    print(f"goal model {dc_loss.mean():.4f}   Poisson baseline {base_loss.mean():.4f}")
    print(f"paired diff {sdiff:+.4f}  (2 SE = {2 * sse:.4f}; negative = the goal model is better)")


if __name__ == "__main__":
    main()
