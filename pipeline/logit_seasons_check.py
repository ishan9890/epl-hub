"""Experiment: does the blend improve if only its logistic regression member learns from older seasons?

Rule written on 22 Dec 2026, before the first run:

- Challenger: the production blend (26 features, odds included) in which the
  logistic regression member is trained on 2010/11 to 2019/20 as well as the
  current seasons, every training match weighted by 0.5 ** (age / 3 years), age
  measured back from the first match of the block being predicted. Its features
  (rolling form, Elo and odds) are built over the whole history, so its Elo starts
  in 2010. The cautious XGBoost member is left exactly as in production. The
  half-life is the one fixed for seasons_check.py and is not tuned.
- Current model: the production blend, both members on the current seasons.
- Test matches, blocks and walk-forward training are those of evaluate.py. The
  challenger's logistic regression trains on matches dated strictly before each
  block's first match.
- Adopt the challenger only if the blend's paired log-loss gain over the current
  blend is more than 2 standard errors, AND it is better in at least 4 of the 6
  blocks, AND no block is worse by more than 0.01. Otherwise keep the current
  model.

Known in advance: this idea comes from seasons_check.py, where the logistic
regression member alone gained 0.0087 ± 0.0072 (6 of 6 blocks) on almost the same
test matches, before odds were features. Choosing the member after seeing that
result means a pass here is weaker evidence than a fresh test; the live tracker
remains the only fully clean check.

For information only, and unable to change the decision: the same challenger with
no decay, and the earlier design in which both members use the older seasons
(now with odds). Read-only: saves models/logit_seasons_check.json and changes no
model.
"""

import json

import numpy as np

from .config import MODELS, OLD_SEASONS, RAW, SEASONS
from .evaluate import MIN_TRAIN, N_BLOCKS, load_labeled
from .features import build_features, core_features, load_played
from .models import decay_weights, make_logit, make_xgb_small
from .odds import attach_odds, load_odds
from .odds_check import MAX_BLOCK_LOSS, MIN_BLOCKS, Z, paired, show
from .xg_check import walk_forward

KEYS = ["Date", "HomeTeam", "AwayTeam"]
HALF_LIFE = 3 * 365.25
PRIMARY = "logit on 10 more seasons, half-life 3y"


def load_long_labeled():
    """Older plus current seasons with the production features, odds included."""
    seasons = OLD_SEASONS + SEASONS
    missing = [s for s in OLD_SEASONS if not (RAW / f"E0_{s}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"missing raw seasons {missing}; run `python -m pipeline.download --old`")
    played = attach_odds(load_played(seasons), load_odds(seasons))
    data, features = build_features(played, use_xg=False, use_odds=True)
    labeled = data.dropna(subset=["target"] + core_features(features)).copy()
    labeled["target"] = labeled["target"].astype(int)
    return labeled.sort_values("Date").reset_index(drop=True), features


def long_history_predictions(long, features, test, starts, half_life):
    """Walk forward on the long history; returns predictions for the test matches in test order."""
    X = long[features].to_numpy(dtype=float)
    y = long["target"].to_numpy()
    look = test[KEYS].merge(long[KEYS].reset_index(names="row"), on=KEYS, how="left", validate="one_to_one")
    if look["row"].isna().any():
        raise ValueError("some test matches are missing from the long history")
    rows = look["row"].astype(int).to_numpy()
    if not (y[rows] == test["target"].to_numpy()).all():
        raise ValueError("targets differ between the two histories")

    out = {m: np.zeros((len(test), 3)) for m in ("logit", "xgb_small")}
    for b, start in starts.items():
        train = (long["Date"] < start).to_numpy()
        sel = (test["block"] == b).to_numpy()
        w = None if half_life is None else decay_weights(long["Date"][train], start, half_life)
        Xt, yt, Xp = X[train], y[train], X[rows[sel]]
        out["logit"][sel] = make_logit().fit(Xt, yt, logisticregression__sample_weight=w).predict_proba(Xp)
        out["xgb_small"][sel] = make_xgb_small().fit(Xt, yt, sample_weight=w).predict_proba(Xp)
    return out


def main():
    base, features = load_labeled()
    current, y, blocks = walk_forward(base, features)
    idx = np.array_split(np.arange(MIN_TRAIN, len(base)), N_BLOCKS)
    starts = {k: base["Date"].iloc[b[0]] for k, b in enumerate(idx, start=1)}
    test = base.iloc[MIN_TRAIN:][KEYS + ["target"]].reset_index(drop=True)
    test["block"] = blocks
    print(f"test: {len(test)} matches in {N_BLOCKS} blocks, {test['Date'].min():%d %b %Y} onward")

    long, long_features = load_long_labeled()
    if long_features != features:
        raise ValueError("feature columns differ between the two histories")
    print(f"labeled matches: current {len(base)}, with older seasons {len(long)}")
    print(f"older-season matches with odds: {long[long['Date'] < base['Date'].min()]['mkt_home'].notna().mean():.1%}")

    decayed = long_history_predictions(long, features, test, starts, HALF_LIFE)
    flat = long_history_predictions(long, features, test, starts, None)
    challengers = {
        PRIMARY: (decayed["logit"] + current["xgb_small"]) / 2,
        "logit on 10 more seasons, no decay": (flat["logit"] + current["xgb_small"]) / 2,
        "both members on 10 more seasons, 3y": (decayed["logit"] + decayed["xgb_small"]) / 2,
    }

    result = {"test_matches": int(len(y)), "variants": {}}
    print(f"\n{'challenger vs current blend':<44}")
    print(f"{'':<16}{'current':>9}{'challenger':>10}{'diff':>9}{'±2 SE':>8}  better in  accuracy")
    for name, p in challengers.items():
        r = paired(p, current["blend"], y, blocks)
        r["draw_prob"] = round(float(current["blend"][:, 1].mean()), 3)
        r["draw_prob_new"] = round(float(p[:, 1].mean()), 3)
        result["variants"][name] = r
        print(f"\n{name} ({'PRIMARY' if name == PRIMARY else 'info only'})")
        show("blend", r)

    member = paired(decayed["logit"], current["logit"], y, blocks)
    result["logit_member"] = member
    print("\nlogistic regression member alone, decayed long history vs current (info only)")
    show("logit", member)

    r = result["variants"][PRIMARY]
    gain = r["diff"] < -Z * r["diff_2se"] / 2
    enough = r["blocks_better"] >= MIN_BLOCKS
    no_bad_block = r["worst_block"] <= MAX_BLOCK_LOSS
    adopt = bool(gain and enough and no_bad_block)
    result["rule"] = {"gain_beyond_2se": bool(gain), "blocks_better_ok": enough, "no_block_worse": no_bad_block}
    result["adopt"] = adopt
    print(
        f"\nDECISION (rule fixed in advance, '{PRIMARY}'): gain beyond {Z:g} SE {gain}, "
        f"better in >= {MIN_BLOCKS} of {N_BLOCKS} blocks {enough}, no block worse by > {MAX_BLOCK_LOSS} "
        f"{no_bad_block} -> " + ("ADOPT" if adopt else "KEEP the current model")
    )

    MODELS.mkdir(exist_ok=True)
    (MODELS / "logit_seasons_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved models/logit_seasons_check.json")


if __name__ == "__main__":
    main()
