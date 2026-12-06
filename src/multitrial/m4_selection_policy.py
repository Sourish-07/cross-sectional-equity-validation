"""Evaluate forecast-selection policies calibrated on earlier, disjoint series."""

import numpy as np
import pandas as pd

from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS, TOLERANCE, coverage_cutoff


def evaluate_m4_policy(pilot: pd.DataFrame, evaluation: pd.DataFrame) -> dict:
    """Compare fallbacks to the selected family's default on changed configurations.

    The diagnostic horizon supplies all policy inputs. Calibration targets 50%
    coverage and never uses the final horizon. Cutoff ties receive a fixed
    probability, and policy losses are averaged over that randomization.
    """
    if pilot["dataset"].duplicated().any() or evaluation["dataset"].duplicated().any():
        raise ValueError("Expected one policy decision per M4 series")
    if set(pilot["dataset"]) & set(evaluation["dataset"]):
        raise ValueError("M4 policy calibration and evaluation series must be disjoint")
    pilot = pilot.loc[~pilot["winner_is_default"]]
    evaluation = evaluation.loc[~evaluation["winner_is_default"]]
    if pilot.empty or evaluation.empty:
        raise ValueError("Both M4 samples must contain validation winners that differ from their default")

    coverage = 0.5
    gain = evaluation["tuning_gain"].to_numpy()
    tune = {
        "always_default": np.zeros(len(evaluation)),
        "always_tune": np.ones(len(evaluation)),
        "random_half": np.full(len(evaluation), coverage),
    }
    cutoffs = {}
    for name, column, direction in (
        ("pooled_rank", "pooled_loss_rank", -1),
        ("within_family_rank", "matched_loss_rank", -1),
        ("paired_diagnostic_gain", "diagnostic_tuning_gain", 1),
    ):
        calibration_score = direction * pilot[column].to_numpy()
        evaluation_score = direction * evaluation[column].to_numpy()
        cutoff, tie_probability = coverage_cutoff(calibration_score, coverage)
        tune[name] = (evaluation_score > cutoff) + tie_probability * (evaluation_score == cutoff)
        cutoffs[name] = {
            "diagnostic_column": column,
            "cutoff": float(direction * cutoff),
            "direction": "lower" if direction < 0 else "higher",
            "tune_probability_on_tie": float(tie_probability),
        }

    # Paired resampling preserves the evaluation sample's frequency mix.
    rng = np.random.default_rng(AUDIT_SEED)
    frequency = evaluation["frequency"].to_numpy()
    groups = [np.flatnonzero(frequency == value) for value in np.unique(frequency)]
    draws = np.column_stack([rng.choice(group, size=(BOOTSTRAP_DRAWS, len(group))) for group in groups])
    policy_gain = {name: probabilities * gain for name, probabilities in tune.items()}
    policies = {}
    for name, probabilities in tune.items():
        observed_gain = policy_gain[name]
        policies[name] = {
            "tuning_rate": float(probabilities.mean()),
            "mean_mase_reduction_vs_default": float(observed_gain.mean()),
            "share_tuned_and_harmed": float(np.mean(probabilities * (gain < -TOLERANCE))),
        }

    comparisons = {}
    for name, reference in (
        ("within_family_rank", "pooled_rank"),
        ("paired_diagnostic_gain", "within_family_rank"),
        ("within_family_rank", "random_half"),
        ("paired_diagnostic_gain", "always_tune"),
    ):
        difference = policy_gain[name] - policy_gain[reference]
        comparisons[f"{name}_minus_{reference}"] = {
            "mean_mase_reduction": float(difference.mean()),
            "series_bootstrap_95": np.quantile(difference[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return {
        "calibration_target_coverage": coverage,
        "calibration_series": len(pilot),
        "evaluation_series": len(evaluation),
        "evaluation_series_by_frequency": evaluation["frequency"].value_counts().sort_index().to_dict(),
        "thresholds": cutoffs,
        "policies": policies,
        "paired_comparisons": comparisons,
    }
