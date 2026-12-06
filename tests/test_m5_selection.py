import numpy as np
import pandas as pd
import pytest

from src.multitrial.m5_forecasts import FAMILIES, HORIZON, forecast_at_origin, squared_error_scale
from src.multitrial.run_m5_selection import assess_policies, candidate_decisions


def test_forecast_panel_and_rmsse_scale():
    history = np.tile(np.arange(7, dtype=float), (2, 120))
    forecasts = forecast_at_origin(history)
    assert forecasts.shape == (2, len(FAMILIES), HORIZON)
    assert np.isfinite(forecasts).all() and forecasts.min() >= 0
    np.testing.assert_array_equal(forecasts[0, 5], np.tile(np.arange(7), 4))
    np.testing.assert_array_equal(squared_error_scale(np.array([[0, 0, 2, 1, 3]])), [2.5])


def test_m5_selection_uses_forward_outcomes_only_to_score_decisions():
    scores = np.ones((1, len(FAMILIES)))
    scores[0, 1] = 0.5
    diagnostic = np.ones_like(scores)
    diagnostic[0, 1] = 3
    diagnostic[0, 0] = 0
    origin = 4 * HORIZON
    meta = pd.DataFrame({"id": ["series"]})
    prior = {0: scores, HORIZON: scores, 2 * HORIZON: scores, 3 * HORIZON: diagnostic}
    report = candidate_decisions({**prior, origin: scores}, (origin,), meta)
    altered = candidate_decisions({**prior, origin: scores + 3}, (origin,), meta)
    assert report["selected_candidate"].item() == 1
    assert report["rolling_validation_candidate"].item() == 0
    assert report["paired_diagnostic_gain"].item() == -3
    outcome = ["tuned_loss", "default_loss", "rolling_validation_loss"]
    pd.testing.assert_frame_equal(report.drop(columns=outcome), altered.drop(columns=outcome))
    assert not report[outcome].equals(altered[outcome])


def test_m5_policy_rejects_calibration_overlap_and_preserves_tie_weights():
    prior = pd.DataFrame({
        "id": ["1", "2"], "item_id": ["a", "b"], "cat_id": "food", "origin": 1, "changed": True,
        "pooled_rank": 0.5, "within_family_rank": 0.4, "paired_diagnostic_gain": 0.0,
        "default_loss": 1.0, "tuned_loss": 2.0, "rolling_validation_loss": 2.5,
    })
    evaluation = prior.assign(id=["3", "4"], item_id=["c", "d"], origin=2)
    report, decisions = assess_policies(prior, evaluation)
    assert decisions["paired_diagnostic_gain_retention"].eq(0.5).all()
    assert report["primary"]["mean_rmsse_reduction"] == 1
    assert assess_policies(prior.assign(tuned_loss=8), evaluation)[0] == report
    with pytest.raises(ValueError, match="separate products"):
        assess_policies(prior, evaluation.assign(item_id=["a", "d"]))
