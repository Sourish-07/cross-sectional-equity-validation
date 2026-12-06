from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.multitrial.budget_rank_audit import compare_budgets, compatible_loss_changes, midrank, summarize


def test_expanded_grid_can_improve_rank_while_worsening_loss():
    grid = pd.DataFrame({
        "dataset": "example", "split": 0, "candidate": list("abcdefgh"),
        "default": [True, False, True, False, False, False, False, False],
        "index": [0, 1, 0, 2, 2, 2, 2, 2],
        "validation": [-2, -3, -4, -1, -5, -5, -5, -5],
        "test": [-2, -1, -3, -3.5, -4, -4, -4, -4],
    })
    result = compare_budgets(grid, small=1, large=2)
    row = result.iloc[0]
    assert row["small_rank"] == 0.5
    assert row["large_rank"] == 3.5 / 8
    assert row["large_rank"] > row["large_reference_small_winner"]
    assert row["winner_effect"] > 0 > row["reference_effect"]
    assert row["winner_effect"] + row["reference_effect"] == pytest.approx(-1 / 16)
    summary = summarize(result)
    assert summary["opposite"] == summary["cross_default"] == summary["favorable_flip_worse"] == 1


def test_reference_midrank_is_monotone_in_score_even_with_ties():
    reference = np.array([1.0, 1.0, 2.0, 3.0])
    ranks = np.array([midrank(reference, value) for value in (0, 1, 1.5, 2, 3, 4)])
    assert ranks.tolist() == [1.0, 0.75, 0.5, 0.375, 0.125, 0.0]
    assert (np.diff(ranks) < 0).all()


@pytest.mark.parametrize(("n", "m"), [(1, 1), (1, 3), (2, 2), (3, 1), (3, 2)])
def test_nested_rank_identification_is_sharp_with_ties(n, m):
    observed = {}
    for values in product(range(n + m), repeat=n + m):
        scores = np.array(values)
        old, new = scores[0], scores[n]
        key = (midrank(scores[:n], old), midrank(scores, new))
        observed.setdefault(key, set()).add(int(np.sign(old - new)))
    for a, b in product(range(1, 2 * n), range(1, 2 * (n + m))):
        old_rank, new_rank = a / (2 * n), b / (2 * (n + m))
        assert compatible_loss_changes(n, m, old_rank, new_rank) == observed.get((old_rank, new_rank), set())
