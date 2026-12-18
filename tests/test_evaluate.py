import numpy as np
import pytest

from pipeline.evaluate import per_match_loss, verdict


def test_per_match_loss_is_negative_log_of_true_class_probability():
    P = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    y = np.array([0, 2])
    assert per_match_loss(P, y) == pytest.approx(-np.log([0.5, 0.8]))


def test_per_match_loss_is_finite_for_zero_probability():
    assert np.isfinite(per_match_loss(np.array([[1.0, 0.0, 0.0]]), np.array([1])))[0]


@pytest.mark.parametrize("diff, expected", [(-0.3, "better"), (0.3, "worse"), (0.05, "unclear")])
def test_verdict_needs_two_standard_errors(diff, expected):
    assert verdict(diff, se=0.1) == expected
