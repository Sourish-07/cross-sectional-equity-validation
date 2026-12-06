import pandas as pd
import pytest

from src.multitrial.rank_replay_metrics import paired_counts, score_window


def test_future_returns_cannot_change_the_selected_portfolio():
    train = pd.DataFrame({"a": [0.05, 0.04, 0.06], "b": [0.01, 0.02, 0.00]}, index=[0, 1, 2])
    test = pd.DataFrame({"a": [0.01, -0.02, 0.00], "b": [0.01, 0.02, 0.03]}, index=[3, 4, 5])
    market = test["b"]
    first = score_window(train, test, market)
    second = score_window(train, test.assign(a=test["a"] + 0.08), market)
    assert first["winner"] == second["winner"] == "a"
    assert first["below_pooled_median"] and not second["below_pooled_median"]
    with pytest.raises(ValueError, match="disjoint"):
        score_window(train, train, market)


def test_strict_median_keeps_ties_separate_from_losses():
    rows = pd.DataFrame({
        "below_pooled_median": [False, False, True],
        "winner_test": [0.1, 0.3, 0.0], "test_median": [0.1, 0.2, 0.1],
        "gain": [-0.1, 0.2, 0.1],
    })
    result = paired_counts(rows, "gain")
    assert result["clear_but_loses"] == result["median_ties"] == result["fails_but_wins"] == 1
