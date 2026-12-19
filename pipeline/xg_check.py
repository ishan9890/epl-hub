"""Experiment: do rolling expected-goals (xG) features improve the production blend?

Rule written on 19 Dec 2026, before the first run:

- Challenger: the production blend (logistic regression + cautious XGBoost, same
  settings) with four extra features: each side's average xG for and xG against
  over its previous 5 matches (at least 3 needed), and their home-minus-away
  differences. Nothing else changes and nothing is tuned.
- Same test matches and blocks as evaluate.py. Rows are chosen on the existing
  features, so both models see exactly the same matches. xG only exists from
  December 2022, so older training rows have no xG: logistic regression fills them
  with the median (its imputer), XGBoost handles missing values natively.
- Adopt xG only if the challenger's paired log-loss gain over the current blend is
  more than 2 standard errors AND it is better in at least 4 of the 6 blocks.
  Otherwise keep the current model.

The two members are compared too, for information only. Read-only: saves
models/xg_check.json and changes no model.
"""

import json

import numpy as np

from .config import MODELS
from .evaluate import FITTERS, MIN_TRAIN, N_BLOCKS, load_labeled, per_match_loss

Z = 2.0
MIN_BLOCKS = 4


def walk_forward(labeled, features):
    """Expanding-window predictions for logit, cautious XGBoost and their blend."""
    X = labeled[features].to_numpy(dtype=float)
    y = labeled["target"].to_numpy()
    preds = {"logit": [], "xgb_small": []}
    blocks = []
    for b, idx in enumerate(np.array_split(np.arange(MIN_TRAIN, len(labeled)), N_BLOCKS), start=1):
        start, stop = int(idx[0]), int(idx[-1]) + 1
        for name in preds:
            preds[name].append(FITTERS[name](X[:start], y[:start], X[start:stop]))
        blocks.append(np.full(stop - start, b))
    preds = {name: np.vstack(parts) for name, parts in preds.items()}
    preds["blend"] = (preds["logit"] + preds["xgb_small"]) / 2
    return preds, y[MIN_TRAIN:], np.concatenate(blocks)


def main():
    base, base_feats = load_labeled(use_xg=False)
    with_xg, xg_feats = load_labeled(use_xg=True)
    same = (base["Date"].values == with_xg["Date"].values).all() and (
        base["HomeTeam"].values == with_xg["HomeTeam"].values
    ).all()
    if len(base) != len(with_xg) or not same:
        raise ValueError("the two feature sets do not use the same matches")

    added = [f for f in xg_feats if f not in base_feats]
    test = with_xg.iloc[MIN_TRAIN:]
    print(f"{len(base)} labeled matches, {len(test)} test matches in {N_BLOCKS} blocks")
    print(f"features: {len(base_feats)} -> {len(xg_feats)} (added {', '.join(added)})")
    print(f"test matches with xG form available: {test[added].notna().all(axis=1).mean():.1%}")

    p_old, y, blocks = walk_forward(base, base_feats)
    p_new, y_new, _ = walk_forward(with_xg, xg_feats)
    assert (y == y_new).all()

    result = {"test_matches": int(len(y)), "added_features": added, "models": {}}
    print(f"\n{'model':<11}{'log loss':>10}{'with xG':>10}{'diff':>9}{'±2 SE':>8}  better in   accuracy (old -> new)")
    for name in ["logit", "xgb_small", "blend"]:
        old_loss, new_loss = per_match_loss(p_old[name], y), per_match_loss(p_new[name], y)
        d = new_loss - old_loss
        diff, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        per_block = [float(d[blocks == k].mean()) for k in range(1, N_BLOCKS + 1)]
        better = sum(1 for x in per_block if x < 0)
        acc_old = float((p_old[name].argmax(axis=1) == y).mean())
        acc_new = float((p_new[name].argmax(axis=1) == y).mean())
        print(
            f"{name:<11}{old_loss.mean():>10.4f}{new_loss.mean():>10.4f}{diff:>+9.4f}{2 * se:>8.4f}"
            f"  {better} of {N_BLOCKS}     {acc_old:.3f} -> {acc_new:.3f}"
        )
        print("           per block: " + "  ".join(f"{x:+.4f}" for x in per_block))
        result["models"][name] = {
            "log_loss": round(float(old_loss.mean()), 4),
            "log_loss_with_xg": round(float(new_loss.mean()), 4),
            "accuracy": round(acc_old, 3),
            "accuracy_with_xg": round(acc_new, 3),
            "diff": round(diff, 4),
            "diff_2se": round(2 * se, 4),
            "per_block": [round(x, 4) for x in per_block],
            "blocks_better": better,
        }

    blend = result["models"]["blend"]
    adopt = blend["diff"] < -Z * blend["diff_2se"] / 2 and blend["blocks_better"] >= MIN_BLOCKS
    result["adopt"] = bool(adopt)
    print(
        f"\nDECISION (rule fixed in advance): adopt xG only if the blend gains more than {Z:g} SE "
        f"and is better in at least {MIN_BLOCKS} of {N_BLOCKS} blocks -> "
        + ("ADOPT xG features" if adopt else "KEEP the current model")
    )

    MODELS.mkdir(exist_ok=True)
    (MODELS / "xg_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved models/xg_check.json")


if __name__ == "__main__":
    main()
