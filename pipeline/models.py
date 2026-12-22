from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_NAME = "Blend + Elo + odds (logistic regression from 2010/11 + cautious XGBoost)"


def make_xgb():
    """The original XGBoost. Kept only for comparison in evaluate.py."""
    return XGBClassifier(
        objective="multi:softprob",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )


def make_xgb_small():
    """A more cautious XGBoost: shallower, fewer trees, more data needed per leaf."""
    return XGBClassifier(
        objective="multi:softprob",
        n_estimators=150,
        max_depth=2,
        min_child_weight=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )


def make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),  # fills missing values (see below)
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def fit_blend(X, y, sample_weight=None):
    """Train both members of the blend. Returns a plain dict, which is safe to save.

    sample_weight: optional weight per training match (None means equal weights).
    """
    return {
        "logit": make_logit().fit(X, y, logisticregression__sample_weight=sample_weight),
        "xgb_small": make_xgb_small().fit(X, y, sample_weight=sample_weight),
    }


def fit_logit(X, y, sample_weight=None):
    return make_logit().fit(X, y, logisticregression__sample_weight=sample_weight)


def decay_weights(dates, reference, half_life_days):
    """Weight each match by 0.5 ** (age / half-life), age measured back from `reference`."""
    age = (reference - dates).dt.days.to_numpy(dtype=float)
    return 0.5 ** (age / half_life_days)


def blend_proba(members, X, X_logit=None):
    """Average the two models' probabilities.

    X_logit: features for the logistic regression member when it was trained on a longer
    history (same columns and matches as X, values from that history); defaults to X."""
    logit_X = X if X_logit is None else X_logit
    return (members["logit"].predict_proba(logit_X) + members["xgb_small"].predict_proba(X)) / 2
