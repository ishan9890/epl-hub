import numpy as np
import pytest

from pipeline import dixon_coles as dc


@pytest.fixture
def model(league):
    return dc.fit(
        league["HomeTeam"],
        league["AwayTeam"],
        league["FTHG"],
        league["FTAG"],
        league["Date"],
        ref_date=league["Date"].max(),
    )


def test_tau_is_one_away_from_low_scores():
    x, y = np.array([2.0, 3.0]), np.array([0.0, 2.0])
    lam = mu = np.ones(2)
    assert np.allclose(dc._tau(x, y, lam, mu, rho=0.1), 1.0)


def test_grids_are_probability_distributions(model):
    grid = dc.predict_grids(model, ["A", "D"], ["D", "A"])
    assert grid.shape == (2, dc.MAX_GOALS + 1, dc.MAX_GOALS + 1)
    assert (grid >= 0).all()
    assert np.allclose(grid.sum(axis=(1, 2)), 1.0)
    assert np.allclose(dc.outcome_probs(grid).sum(axis=1), 1.0)


def test_stronger_team_is_favoured_and_scores_more(model):
    grid = dc.predict_grids(model, ["A"], ["D"])
    p_home, _, p_away = dc.outcome_probs(grid)[0]
    xg_home, xg_away = dc.expected_goals(grid)
    assert p_home > p_away
    assert xg_home[0] > xg_away[0]


def test_unknown_team_gets_average_strength(model):
    grid = dc.predict_grids(model, ["Newcomer"], ["Newcomer"])
    assert np.isfinite(grid).all()
    assert np.allclose(grid.sum(), 1.0)


def test_rescale_hits_target_outcomes(model):
    grid = dc.predict_grids(model, ["A", "B"], ["D", "C"])
    target = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    rescaled = dc.rescale_to_outcomes(grid, target)
    assert np.allclose(dc.outcome_probs(rescaled), target)
    assert np.allclose(rescaled.sum(axis=(1, 2)), 1.0)
