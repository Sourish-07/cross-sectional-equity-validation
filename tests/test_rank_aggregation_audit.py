import pandas as pd
import pytest

from src.multitrial.rank_aggregation_audit import aggregate


def test_fold_agreement_does_not_imply_dataset_mean_agreement():
    result = aggregate(pd.DataFrame({
        "dataset": ["example", "example", "unanimous", "unanimous"],
        "rank_change": [-5 / 7, 1 / 7, 1 / 7, 1 / 7],
        "loss_change": [-0.01, 0.15, 0.02, 0.03],
    }))
    assert result == {
        "datasets": 2, "mean_loss_differs": 2, "lower_rank_higher_loss": 1,
        "higher_rank_lower_loss": 0, "tied_rank_different_loss": 0,
    }


def test_aggregation_audit_checks_fold_directions_before_averaging():
    with pytest.raises(ValueError, match="within-fold loss direction"):
        aggregate(pd.DataFrame({"dataset": ["bad"], "rank_change": [-0.2], "loss_change": [0.01]}))
