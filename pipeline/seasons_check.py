"""Experiment: does training on ten more seasons, with older matches weighted down, improve the blend?

Rule written on 19 Dec 2026, before the first run:

- Challenger: the production blend (logistic regression + cautious XGBoost, same
  settings, same 23 features) trained on 2010/11 to 2019/20 as well as the current
  seasons. Features (rolling form and Elo) are built over the whole history, so
  Elo starts in 2010 instead of 2020. Every training match is weighted by
  0.5 ** (age / 3 years), age measured back from the first match of the block
  being predicted. The half-life of three years was chosen before the run and is
  not tuned.
- Current model: the production blend on the current seasons, equal weights.
- Test matches are frozen from evaluate.py (same matches, same six blocks). Both
  setups train only on matches dated strictly before each block's first match.
- Adopt the challenger only if the blend's paired log-loss gain over the current
  blend is more than 2 standard errors, it is better in at least 4 of the 6 blocks,
  and no block is worse by more than 0.01. Otherwise keep the current model.

Three more variants are printed for information only and cannot change the
decision: ten more seasons with no decay, and half-lives of one and five years.
Read-only: saves models/seasons_check.json and changes no model.
"""

import json

import numpy as np

from .config import MODELS, OLD_SEASONS, RAW, SEASONS
from .evaluate import MIN_TRAIN, N_BLOCKS, load_labeled, per_match_loss
from .features import build_features, load_played
from .models import decay_weights, make_logit, make_xgb_small

KEYS = ["Date", "HomeTeam", "AwayTeam"]
YEAR = 365.25
PRIMARY = "10 more seasons, half-life 3y"
VARIANTS = {  # name: (use old seasons, half-life in days or None)
    PRIMARY: (True, 3 * YEAR),
    "10 more seasons, no decay": (True, None),
    "10 more seasons, half-life 1y": (True, 1 * YEAR),
    "10 more seasons, half-life 5y": (True, 5 * YEAR),
}
Z = 2.0
MIN_BLOCKS = 4
MAX_BLOCK_WORSE = 0.01


def labeled_with_old_seasons():
    missing = [s for s in OLD_SEASONS if not (RAW / f"E0_{s}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"missing raw seasons {missing}; run `python -m pipeline.download --old`")
    data, features = build_features(load_played(OLD_SEASONS + SEASONS))
    labeled = data.dropna(subset=["target"] + features).copy()
    labeled["target"] = labeled["target"].astype(int)
    return labeled.sort_values("Date").reset_index(drop=True), features


def walk_forward(labeled, features, test, starts, half_life=None):
    """Predict the frozen test matches block by block, training only on earlier dates."""
    X = labeled[features].to_numpy(dtype=float)
    y = labeled["target"].to_numpy()
    look = test[KEYS].merge(labeled[KEYS].reset_index(names="row"), on=KEYS, how="left", validate="one_to_one")
    if look["row"].isna().any():
        raise ValueError("some frozen test matches are missing from this setup")
    rows = look["row"].astype(int).to_numpy()
    if not (y[rows] == test["target"].to_numpy()).all():
        raise ValueError("targets differ between setups")

    out = {m: np.zeros((len(test), 3)) for m in ("logit", "xgb_small")}
    sizes = []
    for b, start in starts.items():
        train = (labeled["Date"] < start).to_numpy()
        sel = (test["block"] == b).to_numpy()
        w = None if half_life is None else decay_weights(labeled["Date"][train], start, half_life)
        sizes.append(int(train.sum()))
        out["logit"][sel] = (
            make_logit().fit(X[train], y[train], logisticregression__sample_weight=w).predict_proba(X[rows[sel]])
        )
        out["xgb_small"][sel] = make_xgb_small().fit(X[train], y[train], sample_weight=w).predict_proba(X[rows[sel]])
    out["blend"] = (out["logit"] + out["xgb_small"]) / 2
    return out, sizes


def compare(p_old, p_new, y, blocks):
    res = {}
    for m in ("logit", "xgb_small", "blend"):
        lo, ln = per_match_loss(p_old[m], y), per_match_loss(p_new[m], y)
        d = ln - lo
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        per_block = [float(d[blocks == k].mean()) for k in range(1, N_BLOCKS + 1)]
        res[m] = {
            "log_loss": round(float(lo.mean()), 4),
            "log_loss_new": round(float(ln.mean()), 4),
            "accuracy": round(float((p_old[m].argmax(1) == y).mean()), 3),
            "accuracy_new": round(float((p_new[m].argmax(1) == y).mean()), 3),
            "draw_prob": round(float(p_old[m][:, 1].mean()), 3),
            "draw_prob_new": round(float(p_new[m][:, 1].mean()), 3),
            "diff": round(float(d.mean()), 4),
            "diff_2se": round(2 * se, 4),
            "per_block": [round(x, 4) for x in per_block],
            "blocks_better": sum(1 for x in per_block if x < 0),
        }
    return res


def main():
    base, features = load_labeled()
    idx = np.array_split(np.arange(MIN_TRAIN, len(base)), N_BLOCKS)
    test = base.iloc[MIN_TRAIN:][KEYS + ["target"]].reset_index(drop=True)
    test["block"] = np.concatenate([np.full(len(b), k) for k, b in enumerate(idx, start=1)])
    starts = {k: base["Date"].iloc[b[0]] for k, b in enumerate(idx, start=1)}
    y, blocks = test["target"].to_numpy(), test["block"].to_numpy()
    print(f"frozen test: {len(test)} matches in {N_BLOCKS} blocks, {test['Date'].min():%d %b %Y} onward")

    longer, long_feats = labeled_with_old_seasons()
    if sorted(long_feats) != sorted(features):
        raise ValueError("feature columns differ between setups")
    print(f"labeled matches: current {len(base)}, with older seasons {len(longer)}")

    p_old, size_old = walk_forward(base, features, test, starts)
    print("training matches per block, current:", size_old)

    result = {"test_matches": int(len(test)), "training_current": size_old, "variants": {}}
    for name, (_, half_life) in VARIANTS.items():
        p_new, sizes = walk_forward(longer, features, test, starts, half_life)
        res = compare(p_old, p_new, y, blocks)
        res["training_matches"] = sizes
        result["variants"][name] = res
        tag = "PRIMARY" if name == PRIMARY else "info only"
        print(f"\n=== {name} ({tag}) ===")
        print(f"{'model':<11}{'current':>9}{'new':>9}{'diff':>9}{'±2 SE':>8}  better in   accuracy      draw prob")
        for m in ("logit", "xgb_small", "blend"):
            r = res[m]
            print(
                f"{m:<11}{r['log_loss']:>9.4f}{r['log_loss_new']:>9.4f}{r['diff']:>+9.4f}{r['diff_2se']:>8.4f}"
                f"  {r['blocks_better']} of {N_BLOCKS}     {r['accuracy']:.3f}->{r['accuracy_new']:.3f}"
                f"   {r['draw_prob']:.3f}->{r['draw_prob_new']:.3f}"
            )
            print("           per block: " + "  ".join(f"{x:+.4f}" for x in r["per_block"]))

    blend = result["variants"][PRIMARY]["blend"]
    gain = blend["diff"] < -blend["diff_2se"] * Z / 2
    enough = blend["blocks_better"] >= MIN_BLOCKS
    no_bad_block = max(blend["per_block"]) <= MAX_BLOCK_WORSE
    adopt = bool(gain and enough and no_bad_block)
    result["rule"] = {"gain_beyond_2se": bool(gain), "blocks_better_ok": enough, "no_block_worse": no_bad_block}
    result["adopt"] = adopt
    print(
        f"\nDECISION (rule fixed in advance, '{PRIMARY}'): gain beyond {Z:g} SE {gain}, "
        f"better in >= {MIN_BLOCKS} of {N_BLOCKS} blocks {enough}, no block worse by > {MAX_BLOCK_WORSE} "
        f"{no_bad_block} -> " + ("ADOPT the longer, decayed training set" if adopt else "KEEP the current model")
    )

    MODELS.mkdir(exist_ok=True)
    (MODELS / "seasons_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved models/seasons_check.json")


if __name__ == "__main__":
    main()
