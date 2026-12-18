"""Dixon-Coles experiment. Read-only: prints results, writes no files.

PRE-REGISTERED 29 NOV 2026, BEFORE ANY RUN.

Settings (not tuned, see dixon_coles.py): half-life 365 days, ridge penalty 1.0,
rho bound 0.25, scoreline grid 0..10, equal 1/3 blend weights.

Test set: the frozen 1,329 matches (labeled matches up to 23 Nov 2026), the same six
expanding-window blocks as evaluate.py. Every model trains only on earlier matches.

PRIMARY (home/draw/away): blend + Dixon-Coles (3 members) vs the current 2-member blend,
paired on per-match log loss. PASS only if ALL hold:
  - pooled improvement larger than 2 standard errors,
  - at least 5 of 6 blocks improve,
  - both of the last two blocks improve.
A pass means "run as a shadow model on the live tracker", not "put in production".

SCORES: the log probability of the actual scoreline under Dixon-Coles vs an independent
Poisson baseline (league-average goals from matches before each block). PASS only if the
gain is larger than 2 standard errors AND at least 5 of 6 blocks are better.

Everything else printed (draw rate, goals per block, top-scoreline stats, the refit
variant) is a diagnostic. It decides nothing and cannot rescue a failed primary.
No variants, no re-tuning after seeing results.

Usage (project root, venv active):
    python -m pipeline.dc_check             # primary run
    python -m pipeline.dc_check --refit     # also the refit-every-10-matches variant (report only)
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

from . import dixon_coles as dc
from .evaluate import FITTERS, MIN_TRAIN, N_BLOCKS, load_labeled, per_match_loss
from .features import load_played

CUTOFF = pd.Timestamp("2026-11-23")
EXPECTED_N = 2329  # 1,000 training-only matches + the 1,329 test matches
REFIT_EVERY = 10  # matches per refit in the optional variant


def load_frozen():
    """Labeled matches up to the cutoff, with goals and team names attached."""
    labeled, features = load_labeled()
    labeled = labeled[labeled["Date"] <= CUTOFF].reset_index(drop=True)

    if not all(c in labeled.columns for c in ("FTHG", "FTAG")):
        keys = ["Date", "HomeTeam", "AwayTeam"]
        if not all(k in labeled.columns for k in keys):
            sys.exit(
                "load_labeled() has no goal columns and no team-name columns to join on.\n"
                f"Its columns are: {list(labeled.columns)}\nPaste this line and I will adapt the script."
            )
        played = load_played()[keys + ["FTHG", "FTAG"]]
        labeled = labeled.merge(played, on=keys, how="left", validate="one_to_one")

    if labeled[["FTHG", "FTAG"]].isna().any().any():
        sys.exit("Some matches have no goals after joining. Stopping.")
    if len(labeled) != EXPECTED_N:
        sys.exit(
            f"Expected {EXPECTED_N} labeled matches up to {CUTOFF:%Y-%m-%d}, found {len(labeled)}. "
            "The frozen test set would not be the same. Stopping."
        )
    return labeled, features


def fit_on(labeled, stop, ref_date, start_theta=None):
    tr = labeled.iloc[:stop]
    return dc.fit(tr["HomeTeam"], tr["AwayTeam"], tr["FTHG"], tr["FTAG"], tr["Date"], ref_date, start_theta)


def run(labeled, features, refit):
    X = labeled[features].to_numpy()
    y = labeled["target"].to_numpy()
    hg = labeled["FTHG"].to_numpy().astype(int)
    ag = labeled["FTAG"].to_numpy().astype(int)
    n = len(labeled)

    keys = ("logit", "xgb", "grid", "y", "hg", "ag", "block", "base_logp")
    parts = {k: [] for k in keys}

    for b, idx in enumerate(np.array_split(np.arange(MIN_TRAIN, n), N_BLOCKS), start=1):
        start, stop = int(idx[0]), int(idx[-1]) + 1
        parts["logit"].append(FITTERS["logit"](X[:start], y[:start], X[start:stop]))
        parts["xgb"].append(FITTERS["xgb_small"](X[:start], y[:start], X[start:stop]))

        step = REFIT_EVERY if refit else stop - start
        grids, theta = [], None
        for s in range(start, stop, step):
            e = min(s + step, stop)
            model = fit_on(labeled, s, labeled["Date"].iloc[s], theta)
            theta = model["theta"]
            grids.append(dc.predict_grids(model, labeled["HomeTeam"].iloc[s:e], labeled["AwayTeam"].iloc[s:e]))
        parts["grid"].append(np.concatenate(grids))

        mean_h, mean_a = hg[:start].mean(), ag[:start].mean()
        parts["base_logp"].append(poisson.logpmf(hg[start:stop], mean_h) + poisson.logpmf(ag[start:stop], mean_a))
        parts["y"].append(y[start:stop])
        parts["hg"].append(hg[start:stop])
        parts["ag"].append(ag[start:stop])
        parts["block"].append(np.full(stop - start, b))
        print(f"  block {b}/{N_BLOCKS} done")

    out = {}
    for k, v in parts.items():
        out[k] = np.vstack(v) if k in ("logit", "xgb") else np.concatenate(v)
    return out


def paired(loss_a, loss_b, blocks):
    """A minus B on per-match loss. Negative means A is better."""
    d = loss_a - loss_b
    diff = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    per_block = [float(d[blocks == k].mean()) for k in np.unique(blocks)]
    return diff, se, per_block


def analyze(title, d):
    y, blocks, hg, ag = d["y"], d["block"], d["hg"], d["ag"]
    m = len(y)
    n_blocks = len(np.unique(blocks))

    p_dc = dc.outcome_probs(d["grid"])
    p2 = (d["logit"] + d["xgb"]) / 2
    p3 = (d["logit"] + d["xgb"] + p_dc) / 3
    models = {
        "logistic": d["logit"],
        "cautious XGBoost": d["xgb"],
        "Dixon-Coles": p_dc,
        "blend (2)": p2,
        "blend + DC (3)": p3,
    }
    loss = {name: per_match_loss(P, y) for name, P in models.items()}

    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    print(f"{m} test matches in {n_blocks} blocks\n")
    print(f"{'model':<20}{'log loss':>10}{'accuracy':>10}")
    for name, P in models.items():
        acc = float((P.argmax(axis=1) == y).mean())
        print(f"{name:<20}{loss[name].mean():>10.4f}{acc:>10.3f}")
    print("(check: earlier runs gave blend (2) = 0.994 log loss, 0.529 accuracy)")

    # ---- PRIMARY ----
    diff, se, pb = paired(loss["blend + DC (3)"], loss["blend (2)"], blocks)
    better = sum(1 for v in pb if v < 0)
    passed = diff < -2 * se and better >= 5 and pb[-1] < 0 and pb[-2] < 0
    print("\nPRIMARY: blend + DC (3) minus blend (2); negative = the 3-member blend is better")
    print(f"pooled diff {diff:+.4f}  (2 SE = {2 * se:.4f})")
    print("per block:  " + "  ".join(f"{v:+.4f}" for v in pb))
    print(f"blocks improved: {better} of {n_blocks}; last two improved: {pb[-2] < 0 and pb[-1] < 0}")
    print(f"PRIMARY RESULT: {'PASS (shadow model candidate)' if passed else 'FAIL (blend stays as it is)'}")

    # ---- diagnostic: Dixon-Coles alone ----
    d2, s2, pb2 = paired(loss["Dixon-Coles"], loss["blend (2)"], blocks)
    print("\nDIAGNOSTIC (decides nothing): Dixon-Coles alone minus blend (2)")
    print(f"pooled diff {d2:+.4f}  (2 SE = {2 * s2:.4f}); per block: " + "  ".join(f"{v:+.4f}" for v in pb2))

    # ---- draws ----
    print("\nDRAWS (diagnostic)")
    print(f"actual draw share         {float((y == 1).mean()):.3f}")
    print(f"blend (2) average draw    {float(p2[:, 1].mean()):.3f}")
    print(f"Dixon-Coles average draw  {float(p_dc[:, 1].mean()):.3f}")
    print(f"blend + DC average draw   {float(p3[:, 1].mean()):.3f}")

    # ---- SCORES ----
    gx = np.minimum(hg, dc.MAX_GOALS)
    gy = np.minimum(ag, dc.MAX_GOALS)
    dc_loss = -np.log(np.clip(d["grid"][np.arange(m), gx, gy], 1e-12, None))
    base_loss = -d["base_logp"]
    sd, sse, spb = paired(dc_loss, base_loss, blocks)
    s_better = sum(1 for v in spb if v < 0)
    s_pass = sd < -2 * sse and s_better >= 5
    print("\nSCORES: log loss of the exact scoreline, Dixon-Coles minus Poisson baseline (negative = better)")
    print(f"Dixon-Coles {dc_loss.mean():.4f}   baseline {base_loss.mean():.4f}")
    print(f"pooled diff {sd:+.4f}  (2 SE = {2 * sse:.4f})")
    print("per block:  " + "  ".join(f"{v:+.4f}" for v in spb))
    print(f"SCORE RESULT: {'PASS' if s_pass else 'FAIL'} ({s_better} of {n_blocks} blocks better)")

    # ---- goals per block (diagnostic) ----
    eh, ea = dc.expected_goals(d["grid"])
    print("\nGOALS PER MATCH (diagnostic): predicted vs actual")
    print(f"{'block':<7}{'home pred':>10}{'home act':>10}{'away pred':>10}{'away act':>10}")
    for k in np.unique(blocks):
        sel = blocks == k
        print(f"{k:<7}{eh[sel].mean():>10.2f}{hg[sel].mean():>10.2f}{ea[sel].mean():>10.2f}{ag[sel].mean():>10.2f}")

    # ---- single most likely scoreline (decides how the site should show scores) ----
    flat = d["grid"].reshape(m, -1)
    top = flat.argmax(axis=1)
    tx, ty = np.divmod(top, dc.MAX_GOALS + 1)
    print("\nTOP SCORELINE (diagnostic)")
    print(f"average probability of the single most likely score: {flat.max(axis=1).mean():.3f}")
    print(f"how often that exact score happened:                 {float(((tx == hg) & (ty == ag)).mean()):.3f}")
    print(f"share of matches whose top score is a draw:          {float((tx == ty).mean()):.3f}")


def main():
    refit = "--refit" in sys.argv
    labeled, features = load_frozen()
    print(
        f"{len(labeled)} labeled matches up to {CUTOFF:%Y-%m-%d}; {N_BLOCKS} test blocks after the first {MIN_TRAIN}\n"
    )

    print("Primary run: one Dixon-Coles fit per block")
    analyze("PRIMARY RUN (one fit per block, like the other tests)", run(labeled, features, False))

    if refit:
        print(f"\nRefit run: Dixon-Coles refitted every {REFIT_EVERY} matches (slower)")
        analyze(
            f"REPORT ONLY: refit every {REFIT_EVERY} matches. Cannot rescue a failed primary.",
            run(labeled, features, True),
        )


if __name__ == "__main__":
    main()
