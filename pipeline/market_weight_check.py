"""Experiment: does giving the pre-match betting market more weight improve the production blend?

Rule written on 22 Dec 2026, before the first run:

- Challenger: w * market + (1 - w) * blend, where "blend" is the production model
  (logistic regression + cautious XGBoost, 26 features including the odds) and
  "market" is the margin-free pre-match probabilities from odds.py. Closing odds
  are never used.
- The weight w is one number, chosen on OTHER matches: the seasons 2010/11 to
  2019/20, which no odds experiment has used. The blend is walked forward over
  them exactly as in evaluate.py (first 1,000 matches for training only, then six
  blocks), and w is the value in 0.00, 0.05, ..., 1.00 with the lowest pooled log
  loss there (the smaller weight wins a tie). It is then frozen and applied to the
  current test matches.
- Current model: the production blend. Test matches, blocks and walk-forward
  training are those of evaluate.py.
- Adopt the challenger only if, on the pooled test matches, its paired log-loss
  gain over the current blend is more than 2 standard errors, AND it is better in
  at least 4 of the 6 blocks, AND no block is worse by more than 0.01. Otherwise
  keep the current model.
- If w comes out as 1.00 the challenger is simply the bookmakers' probabilities.
  Passing the rule would then not be enough: publishing them in place of a model
  is a decision about what the project is for, not a statistical one.

Known in advance: odds_check.py already showed the market alone beating the blend
on these test matches (0.9732 against 0.9822). So the direction of the result is
not a surprise, and only the weight is chosen on unseen data. The live tracker
remains the only fully clean test.

For information only, and unable to change the decision: fixed weights of 0.25,
0.50, 0.75 and 1.00, and the challenger against the market alone, which asks
whether the model adds anything to the odds. Read-only: saves
models/market_weight_check.json and changes no model.
"""

import json

from .config import MODELS, OLD_SEASONS, RAW
from .evaluate import MIN_TRAIN, N_BLOCKS, load_labeled, per_match_loss
from .features import build_features, core_features, load_played
from .odds import FEATURES as ODDS_FEATURES
from .odds import attach_odds, load_odds, mix_with_market
from .odds_check import MAX_BLOCK_LOSS, MIN_BLOCKS, Z, paired, show
from .xg_check import walk_forward

WEIGHTS = [round(0.05 * i, 2) for i in range(21)]
INFO_WEIGHTS = [0.25, 0.5, 0.75, 1.0]


def load_old_labeled():
    """Matches of the older seasons with the production features, odds included."""
    missing = [s for s in OLD_SEASONS if not (RAW / f"E0_{s}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"missing raw seasons {missing}; run `python -m pipeline.download --old`")
    played = attach_odds(load_played(OLD_SEASONS), load_odds(OLD_SEASONS))
    data, features = build_features(played, use_xg=False, use_odds=True)
    labeled = data.dropna(subset=["target"] + core_features(features)).copy()
    labeled["target"] = labeled["target"].astype(int)
    return labeled.sort_values("Date").reset_index(drop=True), features


def weight_curve(blend, market, y):
    """Pooled log loss for every candidate weight."""
    return {w: float(per_match_loss(mix_with_market(blend, market, w), y).mean()) for w in WEIGHTS}


def choose_weight(curve):
    """The weight with the lowest log loss; the smaller one wins a tie."""
    return min(sorted(curve), key=lambda w: curve[w])


def passes(r):
    """The adoption rule above, applied to a `paired` result."""
    gain = r["diff"] < -Z * r["diff_2se"] / 2
    return bool(gain and r["blocks_better"] >= MIN_BLOCKS and r["worst_block"] <= MAX_BLOCK_LOSS)


def predictions(labeled, features):
    p, y, blocks = walk_forward(labeled, features)
    return p["blend"], labeled[ODDS_FEATURES].to_numpy(dtype=float)[MIN_TRAIN:], y, blocks


def describe(name, labeled):
    test = labeled.iloc[MIN_TRAIN:]
    covered = test[ODDS_FEATURES].notna().all(axis=1).mean()
    first, last = test["Date"].min(), test["Date"].max()
    print(f"{name}: {len(test)} matches, {first:%d %b %Y} to {last:%d %b %Y}, odds {covered:.1%}")


def main():
    old, old_feats = load_old_labeled()
    new, feats = load_labeled(use_xg=False, use_odds=True)
    if old_feats != feats:
        raise ValueError("feature columns differ between the two periods")
    if old["Date"].max() >= new["Date"].min():
        raise ValueError("the weight must be chosen on matches older than the test data")
    describe("weight chosen on", old)
    describe("tested on", new)

    blend, market, y, blocks = predictions(old, feats)
    curve = weight_curve(blend, market, y)
    weight = choose_weight(curve)
    print("\nlog loss by market weight, older seasons:")
    print("  " + "  ".join(f"{w:.2f}: {curve[w]:.4f}" for w in WEIGHTS[::2]))
    print(f"chosen weight on the market: {weight:.2f}")
    old_result = paired(mix_with_market(blend, market, weight), blend, y, blocks)

    blend, market, y, blocks = predictions(new, feats)
    challenger = mix_with_market(blend, market, weight)
    result = {
        "weight": weight,
        "weight_curve_old_seasons": {f"{w:.2f}": round(v, 4) for w, v in curve.items()},
        "old_seasons": old_result,
        "test_matches": int(len(y)),
        "challenger": paired(challenger, blend, y, blocks),
        "challenger_vs_market": paired(challenger, mix_with_market(blend, market, 1.0), y, blocks),
        "info_weights": {f"{w:.2f}": paired(mix_with_market(blend, market, w), blend, y, blocks) for w in INFO_WEIGHTS},
    }

    print(f"\n{'':<16}{'current':>9}{'new':>10}{'diff':>9}{'±2 SE':>8}  better in  accuracy")
    show("CHALLENGER", result["challenger"])
    print("for information only:")
    show("older seasons", old_result)
    for w, r in result["info_weights"].items():
        show(f"weight {w}", r)
    show("chall. vs market", result["challenger_vs_market"])

    result["adopt"] = passes(result["challenger"])
    print(
        f"\nDECISION (rule fixed in advance): gain of more than {Z:g} SE, better in at least {MIN_BLOCKS} of "
        f"{N_BLOCKS} blocks, no block worse by more than {MAX_BLOCK_LOSS} -> "
        + (f"PASS, market weight {weight:.2f}" if result["adopt"] else "KEEP the current model")
    )

    MODELS.mkdir(exist_ok=True)
    (MODELS / "market_weight_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved models/market_weight_check.json")


if __name__ == "__main__":
    main()
