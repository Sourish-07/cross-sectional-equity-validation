"""Audit candidate-relative ranks against held-out gains over fixed defaults."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SCORE_COLUMNS = ["dataset", "split", "family", "candidate", "default", "validation", "test"]
TOLERANCE = 1e-12
AUDIT_SEED = 20261121
BOOTSTRAP_DRAWS = 2000


def coverage_cutoff(scores: np.ndarray, coverage: float) -> tuple[float, float]:
    """Choose a threshold and tie probability retaining exactly the requested share."""
    count = coverage * len(scores)
    cutoff = np.sort(scores)[-int(np.ceil(count))]
    tie_probability = (count - (scores > cutoff).sum()) / (scores == cutoff).sum()
    return float(cutoff), float(tie_probability)


def paired_rank_auc_difference(report, dataset_codes, resample):
    """Bootstrap delta AUROC with one shared resample for both rank rules."""
    positive = report["positive_tuning_gain"].to_numpy()
    if positive.all() or not positive.any():
        return None
    pooled_bins = np.unique(report["pooled_loss_rank"], return_inverse=True)[1]
    matched_bins = np.unique(report["matched_loss_rank"], return_inverse=True)[1]

    def concordance(bins, weight):
        positives = np.bincount(bins, weights=weight * positive)
        negatives = np.bincount(bins, weights=weight * ~positive)
        lower_scoring_negatives = negatives.sum() - negatives.cumsum()
        return np.dot(positives, lower_scoring_negatives + 0.5 * negatives) / (positives.sum() * negatives.sum())

    differences = []
    for draw in resample:
        weight = np.bincount(draw, minlength=resample.shape[1])[dataset_codes]
        if weight[positive].sum() and weight[~positive].sum():
            differences.append(concordance(matched_bins, weight) - concordance(pooled_bins, weight))
    equal_weights = np.ones(len(report))
    estimate = concordance(matched_bins, equal_weights) - concordance(pooled_bins, equal_weights)
    return {
        "estimate": float(estimate),
        "dataset_bootstrap_95": np.quantile(differences, [0.025, 0.975]).tolist() if differences else None,
        "valid_draws": len(differences),
    }


def audit_selection(scores: pd.DataFrame) -> pd.DataFrame:
    """Assess validation-selected winners. Higher scores are better on both sets.

    Comparisons always retain the winner from the original grid. Equal family
    weighting describes a different reference distribution, not a second search.
    Candidate IDs provide a fixed validation-only tie break, after preferring
    defaults. No test score participates in selection.
    """
    if scores.empty or scores[SCORE_COLUMNS].isna().any().any():
        raise ValueError("A nonempty, complete score table is required")
    if not np.isfinite(scores[["validation", "test"]].to_numpy()).all():
        raise ValueError("Validation and test scores must be finite")
    if not pd.api.types.is_bool_dtype(scores["default"]):
        raise ValueError("The default flag must be Boolean")
    split_keys = ["dataset", "split"]
    family_keys = [*split_keys, "family"]
    if scores.duplicated([*split_keys, "candidate"]).any():
        raise ValueError("Candidate IDs must be unique within each dataset split")
    groups = scores.groupby(family_keys, sort=False, observed=True)
    if not groups["default"].sum().eq(1).all():
        raise ValueError("Every candidate family needs exactly one default per split")

    order = scores.sort_values(
        ["validation", "default", "candidate"], ascending=[False, False, True], kind="stable"
    )
    winners = order.drop_duplicates(split_keys).set_index(split_keys)
    defaults = order.loc[order["default"]]
    default_winners = defaults.drop_duplicates(split_keys).set_index(split_keys)
    report = winners[["family", "candidate", "test"]].rename(columns={"test": "winner_test"})
    report["winner_is_default"] = winners["default"]
    report["default_policy_test"] = default_winners["test"]
    report["default_policy_family"] = default_winners["family"]
    family_defaults = defaults.set_index(family_keys)[["validation", "test"]]
    report = report.join(family_defaults.add_prefix("selected_family_default_"), on=family_keys)
    report["validation_gain"] = winners["validation"] - report["selected_family_default_validation"]
    report["tuning_gain"] = report["winner_test"] - report["selected_family_default_test"]
    report["total_gain"] = report["winner_test"] - report["default_policy_test"]
    report["family_switch_gain"] = report["selected_family_default_test"] - report["default_policy_test"]

    reference = scores.join(report["winner_test"], on=split_keys)
    reference["loss_rank"] = (reference["test"] > reference["winner_test"]).astype(float)
    reference.loc[reference["test"].eq(reference["winner_test"]), "loss_rank"] = 0.5
    cell = reference.groupby(split_keys, sort=False, observed=True)
    report["candidate_count"] = cell.size()
    report["test_median"] = cell["test"].median()
    report["below_pooled_median"] = report["winner_test"] < report["test_median"]
    report["pooled_loss_rank"] = cell["loss_rank"].mean()
    family_cells = reference.groupby(family_keys, sort=False, observed=True)["loss_rank"]
    family_rank = family_cells.mean()
    family_ranks_by_split = family_rank.groupby(level=split_keys, sort=False, observed=True)
    report["family_count"] = family_ranks_by_split.size()
    family_sizes = family_cells.size()
    equal_family_sizes = family_sizes.groupby(level=split_keys, observed=True).nunique().eq(1)
    report["balanced_loss_rank"] = family_ranks_by_split.mean().where(~equal_family_sizes, report["pooled_loss_rank"])
    report["min_family_loss_rank"] = family_ranks_by_split.min()
    report["max_family_loss_rank"] = family_ranks_by_split.max()
    # Centered rank counts are integer half-points. To get either extreme
    # threshold label, double the families on the corresponding side of 0.5.
    centered = family_cells.sum() - 0.5 * family_sizes
    negative = centered.clip(upper=0).groupby(level=split_keys, observed=True).sum()
    positive = centered.clip(lower=0).groupby(level=split_keys, observed=True).sum()
    report["double_family_weights_can_flip_rank"] = (2 * negative + positive < 0) & (
        negative + 2 * positive >= 0
    )
    report = report.join(
        pd.concat([family_rank.rename("matched_loss_rank"), family_sizes.rename("family_candidate_count")], axis=1),
        on=family_keys,
    ).reset_index()
    report["positive_tuning_gain"] = report["tuning_gain"] > TOLERANCE
    return report.sort_values(split_keys).reset_index(drop=True)


def summarize_audit(report: pd.DataFrame, *, seed: int = AUDIT_SEED, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Macro-average over datasets and bootstrap whole datasets, never folds."""
    favorable = report[["pooled_loss_rank", "balanced_loss_rank", "matched_loss_rank"]] < 0.5
    positive = report["positive_tuning_gain"]
    chosen_default = report["winner_is_default"]
    improving = report["total_gain"] > TOLERANCE
    one_percent = 0.01 * report["selected_family_default_test"].abs()
    stats = pd.DataFrame({
        "positive_tuning_gain": positive,
        "zero_tuning_gain": report["tuning_gain"].abs() <= TOLERANCE,
        "negative_tuning_gain": report["tuning_gain"] < -TOLERANCE,
        "winner_is_default": chosen_default,
        "winner_changes_family": report["family"].ne(report["default_policy_family"]),
        "total_gain_positive": improving,
        "total_gain_positive_but_tuning_gain_nonpositive": improving & ~positive,
        "favorable_pooled": favorable["pooled_loss_rank"],
        "strictly_below_pooled_median": report["below_pooled_median"],
        "pooled_half_threshold_tie": report["pooled_loss_rank"].eq(0.5),
        "favorable_balanced": favorable["balanced_loss_rank"],
        "favorable_matched": favorable["matched_loss_rank"],
        "favorable_pooled_but_nonpositive_gain": favorable["pooled_loss_rank"] & ~positive,
        "favorable_matched_but_nonpositive_gain": favorable["matched_loss_rank"] & ~positive,
        "favorable_pooled_but_negative_gain": favorable["pooled_loss_rank"] & (report["tuning_gain"] < -TOLERANCE),
        "favorable_pooled_but_loses_at_least_one_percent": (
            favorable["pooled_loss_rank"] & (report["tuning_gain"] < -TOLERANCE) & (report["tuning_gain"] <= -one_percent)
        ),
        "matched_filters_negative_gains_cleared_by_pooled": (
            favorable["pooled_loss_rank"] & ~favorable["matched_loss_rank"] & (report["tuning_gain"] < -TOLERANCE)
        ),
        "matched_filters_positive_gains_cleared_by_pooled": (
            favorable["pooled_loss_rank"] & ~favorable["matched_loss_rank"] & positive
        ),
        "pooled_and_balanced_disagree": favorable["pooled_loss_rank"].ne(favorable["balanced_loss_rank"]),
        "pooled_and_matched_disagree": favorable["pooled_loss_rank"].ne(favorable["matched_loss_rank"]),
        "opposite_labels_possible_across_family_weights": (
            (report["min_family_loss_rank"] < 0.5) & (report["max_family_loss_rank"] >= 0.5)
        ),
        "double_family_weights_can_flip_rank": report["double_family_weights_can_flip_rank"],
    })
    clustered = stats.groupby(report["dataset"], sort=True).mean()
    matrix = clustered.to_numpy()
    resample = np.random.default_rng(seed).integers(len(clustered), size=(draws, len(clustered)))
    means = matrix[resample].mean(axis=1)
    intervals = np.quantile(means, [0.025, 0.975], axis=0).T.tolist() if draws else [None] * len(stats.columns)
    by_reference = {}
    for column in favorable:
        flagged = favorable[column]
        comparable = flagged & ~chosen_default
        rank = report[column]
        ordered = np.sort(rank.to_numpy())
        at_coverage = {}
        for coverage in (0.25, 0.5, 0.75, 0.9):
            count = coverage * len(rank)
            cutoff = ordered[int(np.ceil(count)) - 1]
            below = rank < cutoff
            tied = rank == cutoff
            weights = below + tied * ((count - below.sum()) / tied.sum())
            at_coverage[str(coverage)] = float(np.dot(weights, ~positive) / count)
        by_reference[column] = {
            "favorable_count": int(flagged.sum()),
            "favorable_nondefault_count": int(comparable.sum()),
            "favorable_nondefault_nonpositive_count": int((comparable & ~positive).sum()),
            "favorable_nondefault_negative_count": int((comparable & (report["tuning_gain"] < -TOLERANCE)).sum()),
            "favorable_positive_count": int((flagged & positive).sum()),
            "favorable_nonpositive_count": int((flagged & ~positive).sum()),
            "gain_discrimination_auroc": float(roc_auc_score(positive, -rank)) if positive.nunique() == 2 else None,
            "nonpositive_gain_rate_at_matched_coverage": at_coverage,
        }
    validation_auc = float(roc_auc_score(positive, report["validation_gain"])) if positive.nunique() == 2 else None
    # A default winner has zero gain by construction. Check discrimination on
    # actual deviations from the default as well as on the complete sample.
    nondefault = report.loc[~chosen_default]
    nondefault_positive = nondefault["positive_tuning_gain"]
    nondefault_auc = {}
    nondefault_difference = None
    if nondefault_positive.nunique() == 2:
        for column in favorable:
            nondefault_auc[column] = float(roc_auc_score(nondefault_positive, -nondefault[column]))
        codes, datasets = pd.factorize(nondefault["dataset"], sort=True)
        nondefault_draws = np.random.default_rng(seed).integers(len(datasets), size=(draws, len(datasets)))
        nondefault_difference = paired_rank_auc_difference(nondefault, codes, nondefault_draws)
    # Hold the selected winner and outcome fixed while removing the selected
    # family's default from both ranking reference sets.
    ablation = nondefault.loc[nondefault["family_candidate_count"].gt(1)].copy()
    without_default = None
    if ablation["positive_tuning_gain"].nunique() == 2:
        gain_column = "diagnostic_tuning_gain" if "diagnostic_tuning_gain" in ablation else "tuning_gain"
        gain = ablation[gain_column]
        default_points = 2 * gain.lt(0) + gain.eq(0)
        for rank, count in (
            ("pooled_loss_rank", ablation["candidate_count"]),
            ("matched_loss_rank", ablation["family_candidate_count"]),
        ):
            points = np.rint(2 * count * ablation[rank])
            ablation[rank] = (points - default_points) / (2 * (count - 1))
        codes, datasets = pd.factorize(ablation["dataset"], sort=True)
        ablation_draws = np.random.default_rng(seed).integers(len(datasets), size=(draws, len(datasets)))
        without_default = {
            "splits": len(ablation),
            "matched_minus_pooled_auroc": paired_rank_auc_difference(ablation, codes, ablation_draws),
        }
    return {
        "datasets": len(clustered),
        "splits": len(report),
        "by_reference": by_reference,
        "validation_gain_auroc": validation_auc,
        "matched_minus_pooled_auroc": paired_rank_auc_difference(
            report, clustered.index.get_indexer(report["dataset"]), resample
        ),
        "nondefault_winners": {
            "datasets": int(nondefault["dataset"].nunique()),
            "splits": len(nondefault),
            "positive_gains": int(nondefault_positive.sum()),
            "auroc": nondefault_auc,
            "matched_minus_pooled_auroc": nondefault_difference,
            "omit_selected_family_default_from_rank": without_default,
        },
        "metrics": {
            name: {
                "dataset_macro_mean": float(clustered[name].mean()),
                "dataset_bootstrap_95": interval,
                "split_count": int(stats[name].sum()),
            }
            for name, interval in zip(clustered.columns, intervals)
        },
    }
