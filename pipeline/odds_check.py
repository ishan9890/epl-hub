"""Experiment: do pre-match bookmaker odds improve the production blend as features?

Rule written on 19 Dec 2026, before the first run:

- Challenger: the production blend (logistic regression + cautious XGBoost, same
  settings, same 23 features) plus three features: the market's home, draw and
  away probabilities, from football-data's PRE-MATCH average odds (Bet365 when the
  average is missing) with the margin removed (see odds.py). Closing odds are
  never used. Nothing else changes and nothing is tuned.
- Same matches, test blocks and walk-forward training as evaluate.py; rows are
  chosen on the existing features, so both models see exactly the same matches.
- Adopt the odds features only if, on the pooled test matches, the challenger's
  paired log-loss gain over the current blend is more than 2 standard errors,
  AND it is better in at least 4 of the 6 blocks, AND no block is worse by more
  than 0.01. Otherwise keep the current model.

Also reported, for information only: each member with odds, and the pre-match
market on its own. Read-only: saves models/odds_check.json and changes no model.
"""

import json

import numpy as np

from .config import MODELS
from .evaluate import MIN_TRAIN, N_BLOCKS, load_labeled, per_match_loss
from .odds import FEATURES as ODDS_FEATURES
from .xg_check import walk_forward

Z = 2.0
MIN_BLOCKS = 4
MAX_BLOCK_LOSS = 0.01


def paired(new, old, y, blocks):
    d = per_match_loss(new, y) - per_match_loss(old, y)
    per_block = [float(d[blocks == k].mean()) for k in range(1, N_BLOCKS + 1)]
    return {
        "log_loss": round(float(per_match_loss(old, y).mean()), 4),
        "log_loss_new": round(float(per_match_loss(new, y).mean()), 4),
        "accuracy": round(float((old.argmax(axis=1) == y).mean()), 3),
        "accuracy_new": round(float((new.argmax(axis=1) == y).mean()), 3),
        "diff": round(float(d.mean()), 4),
        "diff_2se": round(float(2 * d.std(ddof=1) / np.sqrt(len(d))), 4),
        "per_block": [round(x, 4) for x in per_block],
        "blocks_better": sum(1 for x in per_block if x < 0),
        "worst_block": round(max(per_block), 4),
    }


def show(name, r):
    print(
        f"{name:<16}{r['log_loss']:>9.4f}{r['log_loss_new']:>10.4f}{r['diff']:>+9.4f}{r['diff_2se']:>8.4f}"
        f"  {r['blocks_better']} of {N_BLOCKS}   {r['accuracy']:.3f} -> {r['accuracy_new']:.3f}"
    )
    print("                per block: " + "  ".join(f"{x:+.4f}" for x in r["per_block"]))


def main():
    base, base_feats = load_labeled(use_xg=False, use_odds=False)
    with_odds, feats = load_labeled(use_xg=False, use_odds=True)
    same = (base["Date"].values == with_odds["Date"].values).all() and (
        base["HomeTeam"].values == with_odds["HomeTeam"].values
    ).all()
    if len(with_odds) != len(base) or not same or feats != base_feats + ODDS_FEATURES:
        raise ValueError("adding odds changed the matches or the other features")

    test = with_odds.iloc[MIN_TRAIN:]
    print(f"{len(base)} labeled matches, {len(test)} test matches in {N_BLOCKS} blocks")
    print(f"features: {len(base_feats)} -> {len(feats)} (added {', '.join(ODDS_FEATURES)})")
    print(
        f"matches with odds: all {with_odds[ODDS_FEATURES].notna().all(axis=1).mean():.1%}, "
        f"test {test[ODDS_FEATURES].notna().all(axis=1).mean():.1%}"
    )

    p_old, y, blocks = walk_forward(base, base_feats)
    p_new, y_new, _ = walk_forward(with_odds, feats)
    assert (y == y_new).all()
    market = test[ODDS_FEATURES].to_numpy(dtype=float)
    market = np.where(np.isnan(market), p_old["blend"], market)  # only if a match has no odds

    result = {"test_matches": int(len(y)), "added_features": ODDS_FEATURES, "models": {}}
    print(f"\n{'model':<16}{'log loss':>9}{'with odds':>10}{'diff':>9}{'±2 SE':>8}  better in  accuracy")
    for name in ["logit", "xgb_small", "blend"]:
        result["models"][name] = paired(p_new[name], p_old[name], y, blocks)
        show(name, result["models"][name])
    result["market_vs_blend"] = paired(market, p_old["blend"], y, blocks)
    show("market alone", result["market_vs_blend"])
    result["challenger_vs_market"] = paired(p_new["blend"], market, y, blocks)
    show("blend+odds vs mkt", result["challenger_vs_market"])

    b = result["models"]["blend"]
    adopt = b["diff"] < -b["diff_2se"] and b["blocks_better"] >= MIN_BLOCKS and b["worst_block"] <= MAX_BLOCK_LOSS
    result["adopt"] = bool(adopt)
    print(
        f"\nDECISION (rule fixed in advance): adopt odds only if the blend gains more than {Z:g} SE, "
        f"is better in at least {MIN_BLOCKS} of {N_BLOCKS} blocks and no block is worse by more than "
        f"{MAX_BLOCK_LOSS} -> " + ("ADOPT odds features" if adopt else "KEEP the current model")
    )

    MODELS.mkdir(exist_ok=True)
    (MODELS / "odds_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved models/odds_check.json")


if __name__ == "__main__":
    main()
