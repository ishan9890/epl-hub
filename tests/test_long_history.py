import numpy as np
import pandas as pd
import pytest

from pipeline import download as dl
from pipeline.features import align_rows
from pipeline.models import blend_proba


class Fixed:
    """A stand-in model whose probabilities are the first three feature columns."""

    def predict_proba(self, X):
        return np.asarray(X, dtype=float)[:, :3]


def test_logit_member_reads_its_own_features_and_xgboost_the_current_ones():
    members = {"logit": Fixed(), "xgb_small": Fixed()}
    X = np.array([[0.2, 0.3, 0.5]])
    X_long = np.array([[0.6, 0.3, 0.1]])
    assert blend_proba(members, X, X_long) == pytest.approx(np.array([[0.4, 0.3, 0.3]]))
    assert blend_proba(members, X) == pytest.approx(X)


def test_align_rows_follows_the_order_of_the_target_rows():
    source = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "HomeTeam": ["A", "B"],
            "AwayTeam": ["C", "D"],
            "x": [1.0, 2.0],
        }
    )
    rows = source.iloc[[1, 0]][["Date", "HomeTeam", "AwayTeam"]].set_index(pd.Index([7, 9]))
    out = align_rows(source, rows)
    assert list(out["x"]) == [2.0, 1.0]
    assert list(out.index) == [7, 9]


def test_align_rows_refuses_a_missing_match():
    source = pd.DataFrame({"Date": pd.to_datetime(["2026-01-01"]), "HomeTeam": ["A"], "AwayTeam": ["C"]})
    rows = pd.DataFrame({"Date": pd.to_datetime(["2026-01-01"]), "HomeTeam": ["B"], "AwayTeam": ["C"]})
    with pytest.raises(ValueError):
        align_rows(source, rows)


@pytest.fixture
def fetched(tmp_path, monkeypatch):
    """Run download() offline and record which seasons it asked for."""
    seen = []
    monkeypatch.setattr(dl, "RAW", tmp_path)
    monkeypatch.setattr(dl, "OLD_SEASONS", ["1011", "1112"])
    monkeypatch.setattr(dl, "LOGIT_OLD_SEASONS", True)
    monkeypatch.setattr(dl, "read_football_csv", lambda url: seen.append(url) or pd.DataFrame({"a": [1]}))
    for name in ("download_xg", "download_fpl_fixtures"):
        monkeypatch.setattr(dl, name, lambda **kwargs: None)
    (tmp_path / "E0_1011.csv").write_text("a\n1\n")
    return seen


def test_weekly_download_fetches_only_missing_old_seasons(fetched):
    dl.download(only_current=True)
    seasons = [u for u in fetched if "/mmz4281/" in u]
    assert seasons == [dl.BASE.format("1112"), dl.BASE.format(dl.CURRENT)]


def test_full_download_refreshes_every_old_season(fetched):
    dl.download(only_current=False)
    seasons = [u for u in fetched if "/mmz4281/" in u]
    assert seasons[:2] == [dl.BASE.format("1011"), dl.BASE.format("1112")]
