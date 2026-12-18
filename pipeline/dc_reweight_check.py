"""Pre-registered check, written 29 Nov 2026 BEFORE any run. Read-only: prints only.

Question: if the Dixon-Coles scoreline grids are rescaled so their home/draw/away
totals equal the production blend's probabilities (so the scores shown on the site
never contradict the headline percentages), do the score predictions stay useful?

RULE: the rescaled grids are used on the site only if their exact-score log loss beats
the independent-Poisson baseline by more than 2 standard errors AND in at least 5 of 6
blocks (the same bar the raw grids passed). Otherwise the site uses the raw grids,
labelled as a separate goal model.

Rescaled-vs-raw and the top-scoreline statistics are printed for information only.

Usage (project root, venv active):
    python -m pipeline.dc_reweight_check
"""

import numpy as np

from . import dixon_coles as dc
from .dc_check import load_frozen, paired, run
from .evaluate import per_match_loss


def score_loss(grid, hg, ag):
    m = len(hg)
    gx = np.minimum(hg, dc.MAX_GOALS)
    gy = np.minimum(ag, dc.MAX_GOALS)
    return -np.log(np.clip(grid[np.arange(m), gx, gy], 1e-12, None))


def main():
    labeled, features = load_frozen()
    print(f"{len(labeled)} labeled matches up to the cutoff\n")
    print("Fitting Dixon-Coles per block (same as dc_check)")
    d = run(labeled, features, False)

    y, hg, ag, blocks = d["y"], d["hg"], d["ag"], d["block"]
    n_blocks = len(np.unique(blocks))
    m = len(y)

    p_blend = (d["logit"] + d["xgb"]) / 2
    raw = d["grid"]
    rescaled = dc.rescale_to_outcomes(raw, p_blend)

    # sanity: after rescaling, the outcome probabilities must equal the blend's
    gap = float(np.abs(dc.outcome_probs(rescaled) - p_blend).max())
    ll_blend = float(per_match_loss(p_blend, y).mean())
    ll_resc = float(per_match_loss(dc.outcome_probs(rescaled), y).mean())
    print(f"\nSANITY: largest gap between rescaled outcome totals and the blend: {gap:.2e}")
    print(f"outcome log loss, blend {ll_blend:.4f} vs rescaled grids {ll_resc:.4f} (should match)")

    loss_raw = score_loss(raw, hg, ag)
    loss_rs = score_loss(rescaled, hg, ag)
    loss_base = -d["base_logp"]

    print("\nSCORES: exact-scoreline log loss (lower is better)")
    print(f"baseline {loss_base.mean():.4f}   raw Dixon-Coles {loss_raw.mean():.4f}   rescaled {loss_rs.mean():.4f}")

    diff, se, pb = paired(loss_rs, loss_base, blocks)
    better = sum(1 for v in pb if v < 0)
    passed = diff < -2 * se and better >= 5
    print("\nRULE: rescaled minus baseline (negative = rescaled is better)")
    print(f"pooled diff {diff:+.4f}  (2 SE = {2 * se:.4f})")
    print("per block:  " + "  ".join(f"{v:+.4f}" for v in pb))
    print(f"blocks better: {better} of {n_blocks}")
    action = "PASS -> set RESCALE_TO_BLEND = True" if passed else "FAIL -> set RESCALE_TO_BLEND = False"
    print(f"RESCALE RULE: {action} in scores.py")

    d2, s2, pb2 = paired(loss_rs, loss_raw, blocks)
    print("\nINFORMATION ONLY (decides nothing): rescaled minus raw Dixon-Coles")
    print(f"pooled diff {d2:+.4f}  (2 SE = {2 * s2:.4f}); per block: " + "  ".join(f"{v:+.4f}" for v in pb2))

    print("\nTOP SCORELINE after rescaling (information only)")
    flat = rescaled.reshape(m, -1)
    top = flat.argmax(axis=1)
    tx, ty = np.divmod(top, dc.MAX_GOALS + 1)
    print(f"average probability of the single most likely score: {flat.max(axis=1).mean():.3f}")
    print(f"how often that exact score happened:                 {float(((tx == hg) & (ty == ag)).mean()):.3f}")
    print(f"share of matches whose top score is a draw:          {float((tx == ty).mean()):.3f}")


if __name__ == "__main__":
    main()
