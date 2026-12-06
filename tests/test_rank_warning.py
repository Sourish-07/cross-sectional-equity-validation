from itertools import product

import numpy as np
import pandas as pd

from src.multitrial.rank_identification import feasible_default_outcomes
from src.multitrial.rank_warning import build_rows, validation_features


def test_warning_features_never_use_test_outcomes():
    scores = pd.DataFrame({
        "dataset": ["data"] * 4,
        "split": [0] * 4,
        "family": ["A", "A", "B", "B"],
        "candidate": ["a0", "a1", "b0", "b1"],
        "default": [True, False, True, False],
        "validation": [0.7, 1.0, 0.4, 0.3],
        "test": [0.9, 0.8, 0.6, 0.5],
    })
    reversed_outcomes = scores.assign(test=[0.8, 0.9, 0.6, 0.5])
    pd.testing.assert_frame_equal(
        validation_features(scores.drop(columns="test")),
        validation_features(reversed_outcomes),
    )
    assert build_rows(scores)["misleading"].item()
    assert not build_rows(reversed_outcomes)["misleading"].item()


def test_rank_identification_matches_exhaustive_tie_and_order_cases():
    for count in range(2, 7):
        rank_points = np.arange(1, 2 * count)
        actual = feasible_default_outcomes(rank_points / (2 * count), np.full(len(rank_points), count))
        expected = np.zeros_like(actual)
        for others in product(range(3), repeat=count - 1):
            expected[sum(others), others[0]] = True
        np.testing.assert_array_equal(actual, expected)
