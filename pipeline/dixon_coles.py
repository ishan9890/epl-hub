"""Dixon-Coles goal model: Poisson goals, a low-score correction and time decay.

The settings below were fixed in advance and are NOT tuned. Changing them after
seeing test results would be selection bias.

Nothing in the production pipeline imports this file.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

HALF_LIFE_DAYS = 365   # a match this many days old counts half as much
PENALTY = 1.0          # ridge penalty: pulls team strengths toward average
RHO_BOUND = 0.25       # keeps the low-score correction in a sane range
MAX_GOALS = 10         # the scoreline grid covers 0..10 goals per side
N_FIXED = 3            # parameters before the team strengths: mu0, home, rho


def _tau(x, y, lam, mu, rho):
    """Dixon-Coles correction for the four low scorelines; 1 for every other score."""
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def fit(home_teams, away_teams, home_goals, away_goals, dates, ref_date, start=None):
    """Fit attack and defence strengths by weighted maximum likelihood.

    Returns a plain dict (safe to pickle). Higher att = scores more.
    Higher dfn = concedes more (a leakier defence).
    """
    home_teams = list(home_teams)
    away_teams = list(away_teams)
    teams = sorted(set(home_teams) | set(away_teams))
    index = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    h = np.array([index[t] for t in home_teams])
    a = np.array([index[t] for t in away_teams])
    x = np.asarray(home_goals, dtype=float)
    y = np.asarray(away_goals, dtype=float)

    dates = pd.to_datetime(pd.Series(np.asarray(dates)))
    age = (pd.Timestamp(ref_date) - dates).dt.days.to_numpy()
    w = 0.5 ** (np.clip(age, 0, None) / HALF_LIFE_DAYS)

    def neg_log_likelihood(theta):
        mu0, home, rho = theta[0], theta[1], theta[2]
        att = theta[N_FIXED:N_FIXED + n]
        dfn = theta[N_FIXED + n:]
        lam = np.exp(mu0 + home + att[h] + dfn[a])   # expected home goals
        mu = np.exp(mu0 + att[a] + dfn[h])           # expected away goals
        tau = np.clip(_tau(x, y, lam, mu, rho), 1e-10, None)
        ll = x * np.log(lam) - lam + y * np.log(mu) - mu + np.log(tau)
        return -(w * ll).sum() + PENALTY * (att @ att + dfn @ dfn)

    if start is None or len(start) != N_FIXED + 2 * n:
        theta0 = np.zeros(N_FIXED + 2 * n)
        theta0[0] = np.log(max((x.mean() + y.mean()) / 2, 0.1))
    else:
        theta0 = np.asarray(start, dtype=float)

    bounds = [(None, None), (None, None), (-RHO_BOUND, RHO_BOUND)] + [(None, None)] * (2 * n)
    res = minimize(neg_log_likelihood, theta0, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500})
    if not res.success:
        print(f"  warning: optimiser stopped early ({res.message})")

    return {
        "teams": index,
        "mu0": float(res.x[0]),
        "home": float(res.x[1]),
        "rho": float(res.x[2]),
        "att": res.x[N_FIXED:N_FIXED + n].copy(),
        "dfn": res.x[N_FIXED + n:].copy(),
        "theta": res.x.copy(),
    }


def predict_grids(model, home_names, away_names):
    """Probability of every scoreline for each match.

    Returns an array of shape (matches, MAX_GOALS + 1, MAX_GOALS + 1).
    Entry [i, x, y] is P(home scores x, away scores y). A team the model has
    never seen gets average strengths (0).
    """
    home_names = list(home_names)
    away_names = list(away_names)
    idx = model["teams"]

    def look(names, values):
        return np.array([values[idx[t]] if t in idx else 0.0 for t in names])

    lam = np.exp(model["mu0"] + model["home"] + look(home_names, model["att"]) + look(away_names, model["dfn"]))
    mu = np.exp(model["mu0"] + look(away_names, model["att"]) + look(home_names, model["dfn"]))
    rho = model["rho"]

    k = np.arange(MAX_GOALS + 1)
    px = poisson.pmf(k[None, :], lam[:, None])
    py = poisson.pmf(k[None, :], mu[:, None])
    grid = px[:, :, None] * py[:, None, :]

    grid[:, 0, 0] *= np.clip(1 - lam * mu * rho, 1e-10, None)
    grid[:, 0, 1] *= np.clip(1 + lam * rho, 1e-10, None)
    grid[:, 1, 0] *= np.clip(1 + mu * rho, 1e-10, None)
    grid[:, 1, 1] *= np.clip(1 - rho, 1e-10, None)

    grid /= grid.sum(axis=(1, 2), keepdims=True)   # fixes the tiny cut-off at 10 goals
    return grid


def outcome_probs(grid):
    """Home / draw / away probabilities (columns 0, 1, 2) from the scoreline grids."""
    k = np.arange(MAX_GOALS + 1)
    home_win = k[:, None] > k[None, :]
    draw = k[:, None] == k[None, :]
    away_win = k[:, None] < k[None, :]
    return np.column_stack([
        (grid * home_win).sum(axis=(1, 2)),
        (grid * draw).sum(axis=(1, 2)),
        (grid * away_win).sum(axis=(1, 2)),
    ])


def expected_goals(grid):
    """Average goals for the home and away side implied by each grid."""
    k = np.arange(MAX_GOALS + 1)
    home = (grid.sum(axis=2) * k).sum(axis=1)
    away = (grid.sum(axis=1) * k).sum(axis=1)
    return home, away


def rescale_to_outcomes(grid, target):
    """Rescale each scoreline grid so its home/draw/away totals equal `target`.

    `target` has one row of three probabilities per match. The shape of the grid
    within each outcome (which home wins are likelier, which draws) is kept; only
    the three totals change. This makes the scores agree with a headline H/D/A.
    """
    target = np.asarray(target, dtype=float)
    target = target / target.sum(axis=1, keepdims=True)
    ratio = target / np.clip(outcome_probs(grid), 1e-9, None)

    k = np.arange(MAX_GOALS + 1)
    kind = np.where(k[:, None] > k[None, :], 0, np.where(k[:, None] == k[None, :], 1, 2))
    out = grid * ratio[:, kind]                      # ratio[:, kind] has shape (m, 11, 11)
    return out / out.sum(axis=(1, 2), keepdims=True)
