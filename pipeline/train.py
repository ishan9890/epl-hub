import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from .config import LOGIT_HALF_LIFE_DAYS, LOGIT_OLD_SEASONS, MODELS
from .features import align_rows, build_features, build_long_features, core_features, load_played
from .models import MODEL_NAME, blend_proba, decay_weights, fit_blend, fit_logit
from .odds import is_odds_feature

TEST_SIZE = 380  # newest matches held back for a quick honest check


def score(y_true, probs):
    probs = probs / probs.sum(axis=1, keepdims=True)
    return {
        "accuracy": round(float(accuracy_score(y_true, probs.argmax(axis=1))), 3),
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 3),
    }


def labeled_rows(data, features):
    labeled = data.dropna(subset=["target"] + core_features(features)).copy()
    labeled["target"] = labeled["target"].astype(int)
    return labeled.sort_values("Date").reset_index(drop=True)


def long_logit(long, features, before=None):
    """Logistic regression on the long history: matches dated before `before` (all if None),
    weighted by age measured back from `before` (or from the newest match)."""
    rows = long if before is None else long[long["Date"] < before]
    reference = rows["Date"].max() if before is None else before
    weights = decay_weights(rows["Date"], reference, LOGIT_HALF_LIFE_DAYS)
    return fit_logit(rows[features], rows["target"], sample_weight=weights)


def train():
    played = load_played()
    data, features = build_features(played)

    labeled = labeled_rows(data, features)
    # the logistic regression member learns from the older seasons too (see config.py)
    long = labeled_rows(*build_long_features()) if LOGIT_OLD_SEASONS else None

    train_set = labeled.iloc[:-TEST_SIZE]
    test_set = labeled.iloc[-TEST_SIZE:]
    X_train, y_train = train_set[features], train_set["target"]
    X_test, y_test = test_set[features], test_set["target"]
    print(f"training on {len(train_set)} matches, testing on {len(test_set)}")

    # quick check: learn from older matches, test on the newest 380
    rates = np.bincount(y_train, minlength=3) / len(y_train)
    base = score(y_test, np.tile(rates, (len(test_set), 1)))

    check = fit_blend(X_train, y_train)
    X_test_logit = None
    if long is not None:
        check["logit"] = long_logit(long, features, before=test_set["Date"].min())
        X_test_logit = align_rows(long, test_set)[features]
    results = {
        "baseline (class rates)": base,
        "logistic regression": score(y_test, check["logit"].predict_proba(X_test if long is None else X_test_logit)),
        "cautious XGBoost": score(y_test, check["xgb_small"].predict_proba(X_test)),
        "blend (saved model)": score(y_test, blend_proba(check, X_test, X_test_logit)),
    }
    print(f"\n{'model':<26}{'accuracy':>10}{'log loss':>10}")
    for name, s in results.items():
        print(f"{name:<26}{s['accuracy']:>10}{s['log_loss']:>10}")
    blend_score = results["blend (saved model)"]

    # final model: learn from ALL finished matches, then save it
    final = fit_blend(labeled[features], labeled["target"])
    if long is not None:
        final["logit"] = long_logit(long, features)
    bundle = {"members": final, "features": features, "name": MODEL_NAME, "logit_long_history": long is not None}
    # Odds for a fixture appear only once football-data publishes them, so a copy of the
    # blend without odds is saved too; predict.py uses it for fixtures with no odds yet.
    no_odds = [f for f in features if not is_odds_feature(f)]
    if no_odds != features:
        fallback = fit_blend(labeled[no_odds], labeled["target"])
        if long is not None:
            fallback["logit"] = long_logit(long, no_odds)
        bundle["fallback"] = {"members": fallback, "features": no_odds}
    MODELS.mkdir(exist_ok=True)
    joblib.dump(bundle, MODELS / "match_model.joblib")

    metrics = {
        "model_name": MODEL_NAME,
        "test_period": f"{test_set['Date'].min():%d %b %Y} to {test_set['Date'].max():%d %b %Y}",
        "test_matches": int(len(test_set)),
        "accuracy": blend_score["accuracy"],
        "log_loss": blend_score["log_loss"],
        "baseline_accuracy": base["accuracy"],
        "baseline_log_loss": base["log_loss"],
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nmodel and metrics saved.")
    return metrics


if __name__ == "__main__":
    train()
