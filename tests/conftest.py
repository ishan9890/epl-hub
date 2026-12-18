"""Shared fixtures for the test suite."""

import pandas as pd
import pytest

from tests.helpers import make_matches


@pytest.fixture
def league():
    """Four teams playing each other twice: a strong side (A) and a weak one (D)."""
    teams = ["A", "B", "C", "D"]
    strength = {"A": 3, "B": 2, "C": 1, "D": 0}
    rows, day = [], pd.Timestamp("2026-08-01")
    for _ in range(2):
        for home in teams:
            for away in teams:
                if home == away:
                    continue
                gap = strength[home] - strength[away]
                rows.append((day, home, away, max(gap, 0) + 1, max(-gap, 0)))
                day += pd.Timedelta(days=3)
    return make_matches(rows)
