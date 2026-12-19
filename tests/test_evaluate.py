import numpy as np
import pandas as pd
import pytest

from pipeline.evaluate import per_match_loss, verdict
from pipeline.models import decay_weights


def test_per_match_loss_is_negative_log_of_true_class_probability():
    P = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    y = np.array([0, 2])
    assert per_match_loss(P, y) == pytest.approx(-np.log([0.5, 0.8]))


def test_per_match_loss_is_finite_for_zero_probability():
    assert np.isfinite(per_match_loss(np.array([[1.0, 0.0, 0.0]]), np.array([1])))[0]


@pytest.mark.parametrize("diff, expected", [(-0.3, "better"), (0.3, "worse"), (0.05, "unclear")])
def test_verdict_needs_two_standard_errors(diff, expected):
    assert verdict(diff, se=0.1) == expected


def test_decay_weights_halve_every_half_life():
    ref = pd.Timestamp("2026-01-01")
    dates = pd.Series(pd.to_datetime(["2026-01-01", "2025-01-01", "2024-01-02"]))
    w = decay_weights(dates, ref, half_life_days=365)
    assert w[0] == 1.0
    assert abs(w[1] - 0.5) < 1e-9
    assert abs(w[2] - 0.25) < 1e-9
