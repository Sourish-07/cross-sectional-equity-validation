import numpy as np
import pandas as pd
import pytest

from src.multitrial.m4_selection_policy import evaluate_m4_policy
from src.multitrial.run_m4_replication import GRIDS, score_series
from src.multitrial.selection_audit import SCORE_COLUMNS, audit_selection, summarize_audit
from src.multitrial.tabrepo_scores import equal_budget_tabrepo, load_tabrepo


def score_grid() -> pd.DataFrame:
    return pd.DataFrame([
        ("task", 0, "A", "a_default", True, 0.8, 0.9),
        ("task", 0, "A", "a_tuned", False, 1.0, 0.8),
        ("task", 0, "A", "a_other", False, 0.7, 0.85),
        ("task", 0, "B", "b_default", True, 0.85, 0.2),
        ("task", 0, "B", "b_tuned", False, 0.9, 0.5),
    ], columns=SCORE_COLUMNS)


def test_family_gain_and_ranks_answer_distinct_questions():
    report = audit_selection(score_grid()).iloc[0]
    assert report.candidate == "a_tuned"
    assert report.default_policy_family == "B"
    assert report.pooled_loss_rank == pytest.approx(0.5)
    assert report.matched_loss_rank == pytest.approx(5 / 6)
    assert report.balanced_loss_rank == pytest.approx(5 / 12)
    assert report.tuning_gain == pytest.approx(-0.1)
    assert report.total_gain == pytest.approx(0.6)
    assert report.family_switch_gain + report.tuning_gain == pytest.approx(report.total_gain)
    assert report.double_family_weights_can_flip_rank


def test_losing_configurations_change_rank_without_changing_selection_or_gain():
    scores = score_grid()
    original = audit_selection(scores).iloc[0]
    extra = scores.loc[scores["candidate"].eq("b_tuned")].assign(candidate="b_tuned_copy")
    enlarged = audit_selection(pd.concat([scores, extra], ignore_index=True)).iloc[0]
    assert enlarged.candidate == original.candidate
    assert enlarged.tuning_gain == original.tuning_gain
    assert enlarged.matched_loss_rank == original.matched_loss_rank
    assert enlarged.balanced_loss_rank == original.balanced_loss_rank
    assert enlarged.pooled_loss_rank < 0.5


def test_tied_validation_prefers_default_independently_of_test_scores_and_row_order():
    scores = score_grid()
    scores.loc[scores["candidate"].eq("a_default"), "validation"] = 1.0
    shuffled = scores.sample(frac=1, random_state=1).assign(test=-scores["test"])
    assert audit_selection(scores)["candidate"].item() == "a_default"
    assert audit_selection(shuffled)["candidate"].item() == "a_default"


@pytest.mark.parametrize("problem", ["duplicate", "no_default", "infinite"])
def test_invalid_scores_are_rejected(problem):
    scores = score_grid()
    if problem == "duplicate":
        scores.loc[1, "candidate"] = scores.loc[0, "candidate"]
    elif problem == "no_default":
        scores.loc[0, "default"] = False
    else:
        scores.loc[1, "validation"] = np.inf
    with pytest.raises(ValueError):
        audit_selection(scores)


def test_macro_averaging_weights_data_sets_equally():
    report = audit_selection(score_grid())
    positive = report.assign(dataset="another_dataset", tuning_gain=0.2, positive_tuning_gain=True)
    report = pd.concat([report, positive, positive.assign(split=1)], ignore_index=True)
    result = summarize_audit(report, draws=20)
    metric = result["metrics"]["positive_tuning_gain"]
    assert result["datasets"] == 2
    assert metric["dataset_macro_mean"] == 0.5
    assert metric["split_count"] == 2
    assert result["by_reference"]["matched_loss_rank"]["gain_discrimination_auroc"] == 0.5
    assert result["matched_minus_pooled_auroc"]["estimate"] == 0


def test_tabrepo_loader_keeps_default_and_matched_random_budget(tmp_path):
    path = tmp_path / "configs.csv"
    pd.DataFrame([
        ("task", 0, name, 0.1, 0.2, "roc_auc", "binary") for name in (
            "A_c1_BAG_L1", "A_c2_BAG_L1", "A_r1_BAG_L1", "B_c1_BAG_L1", "B_r1_BAG_L1", "C_r1_BAG_L1"
        )
    ], columns=["dataset", "fold", "framework", "metric_error", "metric_error_val", "metric", "problem_type"]).to_csv(path, index=False)
    scores, coverage, _ = load_tabrepo(path)
    balanced = equal_budget_tabrepo(scores, 1)
    assert coverage["excluded_finite_rows"] == 1
    assert scores["validation"].eq(-0.2).all()
    assert set(balanced["candidate"]) == {"A_c1_BAG_L1", "A_r1_BAG_L1", "B_c1_BAG_L1", "B_r1_BAG_L1"}


def test_future_m4_values_do_not_affect_selection_or_diagnostic_scores():
    history = np.arange(1.0, 41.0)
    first = pd.DataFrame(score_series(history, np.arange(41.0, 47.0), 6, 1))
    second = pd.DataFrame(score_series(history, np.arange(51.0, 57.0), 6, 1))
    assert first["default"].sum() == len(GRIDS)
    pd.testing.assert_frame_equal(first.drop(columns="test"), second.drop(columns="test"))
    assert not first["test"].equals(second["test"])
    assert score_series(np.ones(40), np.ones(6), 6, 1) == []


def test_auroc_for_nondefault_winners_removes_default_ties():
    loss = audit_selection(score_grid())
    win = loss.assign(dataset="win", tuning_gain=0.1, positive_tuning_gain=True, matched_loss_rank=0.1)
    default = loss.assign(dataset="default", winner_is_default=True, tuning_gain=0.0, matched_loss_rank=0.0)
    result = summarize_audit(pd.concat([loss, win, default], ignore_index=True), draws=0)
    assert result["by_reference"]["matched_loss_rank"]["gain_discrimination_auroc"] == 0.5
    assert result["nondefault_winners"]["splits"] == 2
    assert result["nondefault_winners"]["auroc"]["matched_loss_rank"] == 1.0
    assert result["nondefault_winners"]["matched_minus_pooled_auroc"]["estimate"] == 0.5


def test_m4_policy_uses_diagnostic_values_and_rejects_overlapping_series():
    pilot = pd.DataFrame({
        "dataset": ["Y1", "Y2", "Y3", "Y4"], "frequency": "Yearly", "winner_is_default": False,
        "pooled_loss_rank": [0.1, 0.3, 0.3, 0.9], "matched_loss_rank": [0.1, 0.3, 0.3, 0.9],
        "diagnostic_tuning_gain": [1.0, 0.0, 0.0, -1.0], "tuning_gain": [0.1, -0.2, 0.3, -0.4],
    })
    evaluation = pilot.assign(dataset=["Y5", "Y6", "Y7", "Y8"],
                              pooled_loss_rank=[0.2, 0.3, 0.35, 0.1], tuning_gain=[0.2, -0.2, -0.4, 0.1])
    results = evaluate_m4_policy(pilot, evaluation)
    assert results["thresholds"]["pooled_rank"]["cutoff"] == 0.3
    assert results["thresholds"]["pooled_rank"]["tune_probability_on_tie"] == 0.5
    assert results["policies"]["pooled_rank"]["tuning_rate"] == 0.625
    assert results["policies"]["pooled_rank"]["mean_mase_reduction_vs_default"] == pytest.approx(0.05)
    assert evaluate_m4_policy(pilot.assign(tuning_gain=-pilot.tuning_gain), evaluation) == results
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_m4_policy(pilot, pilot)
