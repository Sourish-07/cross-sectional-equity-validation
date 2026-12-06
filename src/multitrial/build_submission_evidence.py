"""Recompute paper results from saved observations and build manuscript assets."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.multitrial.adaptive_rank_audit import audit as audit_adaptive_rank
from src.multitrial.budget_rank_audit import summarize as summarize_budget_rank
from src.multitrial.matched_search_comparison import compare as compare_matched_search, paired_rows
from src.multitrial.panel_rank_audit import summarize as summarize_panel_ranks
from src.multitrial.m4_selection_policy import evaluate_m4_policy
from src.multitrial.pmlb_policy_replication import fixed_winner_sensitivity
from src.multitrial.rank_aggregation_audit import aggregate, from_budget
from src.multitrial.rank_identification import summarize_identification
from src.multitrial.rank_warning import compare
from src.multitrial.rank_replay_metrics import dataset_policy_decisions, paired_counts, summarize_tabular
from src.multitrial.run_m5_selection import assess_policies
from src.multitrial.selection_audit import TOLERANCE, audit_selection, summarize_audit
from src.multitrial.ucr_policy_replication import summarize_ucr
from src.multitrial.tabarena_policy_audit import summarize_tasks

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def verify_match(rebuilt, saved, label: str) -> None:
    if isinstance(rebuilt, dict):
        for key, value in rebuilt.items():
            verify_match(value, saved[str(key)], f"{label}.{key}")
    elif isinstance(rebuilt, list):
        if len(rebuilt) != len(saved):
            raise ValueError(f"Length mismatch for {label}")
        for index, (actual, expected) in enumerate(zip(rebuilt, saved)):
            verify_match(actual, expected, f"{label}[{index}]")
    elif isinstance(rebuilt, float) and isinstance(saved, (float, int)):
        if not math.isclose(rebuilt, saved, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError(f"{label}: {rebuilt} != {saved}")
    elif rebuilt != saved:
        raise ValueError(f"{label}: {rebuilt} != {saved}")


def estimate_text(estimate: float, interval: list[float], digits: int = 3) -> str:
    return f"${estimate:.{digits}f}\\;[{interval[0]:.{digits}f},\\,{interval[1]:.{digits}f}]$"


def strict_policy(report: pd.DataFrame) -> dict:
    result = summarize_tabular(report.assign(
        below_pooled_median=report["winner_test"].le(report["test_median"])
    ))
    result["below_or_equal_to_median"] = result.pop("below_median")
    result["task_level_majority_rule"] = dataset_policy_decisions(report)
    return result


def build(root: Path, output: Path) -> None:
    source_hashes = {}

    def read(relative: str):
        path = root / relative
        with path.open("rb") as stream:
            source_hashes[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix == ".csv":
            return pd.read_csv(path, float_precision="round_trip")
        return pd.read_parquet(path)

    cells = {}
    diagnostics = {}
    tab_reports = {}
    tab_summary = read("selection_study_final/tabrepo/summary.json")
    for label, grid in (("TabNatural", "natural"), ("TabEqual", "equal_budget_20")):
        rows = read(f"selection_study_final/tabrepo/{grid}_splits.csv")
        reproduced = summarize_audit(rows)
        verify_match(reproduced, tab_summary[grid], label)
        tab_reports[label] = rows
        diagnostics[label] = reproduced["nondefault_winners"]
    identified = read("rank_identification.json")
    for label, file in (("TabNatural", "natural_splits.csv"), ("TabEqual", "equal_budget_20_splits.csv")):
        for reference, stats in summarize_identification(tab_reports[label]).items():
            verify_match(stats, identified[file][reference], f"{label}.{reference}.identification")
    natural = tab_reports["TabNatural"]
    metrics = tab_summary["natural"]["metrics"]
    tab_counts = strict_policy(natural)
    for key, metric in (
        ("TabFavorable", "favorable_pooled"), ("TabFalseClear", "favorable_pooled_but_negative_gain"),
        ("TabMaterial", "favorable_pooled_but_loses_at_least_one_percent"),
        ("TabUnbounded", "opposite_labels_possible_across_family_weights"),
        ("TabDouble", "double_family_weights_can_flip_rank"), ("TabRebalance", "pooled_and_balanced_disagree"),
    ):
        cells[key] = metrics[metric]["split_count"]
    unfavorable = natural["pooled_loss_rank"].ge(0.5)
    cells.update({
        "TabTasks": natural["dataset"].nunique(), "TabSplits": len(natural),
        "TabUnfavorable": int(unfavorable.sum()),
        "TabUnfavorableWins": int((unfavorable & natural["positive_tuning_gain"]).sum()),
        "TabEqualDouble": tab_summary["equal_budget_20"]["metrics"]["double_family_weights_can_flip_rank"]["split_count"],
        "TabStrictClear": tab_counts["clear"], "TabStrictLoss": tab_counts["clear_but_loses"],
        "TabStrictRate": f'{100 * tab_counts["clear_but_loses"] / tab_counts["clear"]:.1f}\\%',
        "TabTaskClear": tab_counts["task_level_majority_rule"]["majority_strict_rank_clear"],
        "TabTaskLoss": tab_counts["task_level_majority_rule"]["majority_clear_but_mean_loss"],
        "TabPooledId": identified["natural_splits.csv"]["pooled"]["sign_identified"],
        "TabFamilyId": identified["natural_splits.csv"]["within_family"]["sign_identified"],
        "TabAmbiguous": identified["natural_splits.csv"]["within_family"]["both_win_and_loss_feasible"],
        "TabEqualAmbiguous": identified["equal_budget_20_splits.csv"]["within_family"]["both_win_and_loss_feasible"],
        "TabPooledAuc": f'{diagnostics["TabNatural"]["auroc"]["pooled_loss_rank"]:.3f}',
        "TabFamilyAuc": f'{diagnostics["TabNatural"]["auroc"]["matched_loss_rank"]:.3f}',
    })
    pilot = read("selection_study_final/m4_pilot/next_horizon_splits.csv")
    cohorts = {"MFourPilot": set(read("selection_study_final/m4_pilot/sample.csv")["dataset"])}
    for label, folder in (("MFourEval", "m4"), ("MFourHold", "m4_holdout")):
        prefix = f"selection_study_final/{folder}"
        same = read(f"{prefix}/same_horizon_splits.csv")
        next_horizon = read(f"{prefix}/next_horizon_splits.csv")
        cohorts[label] = set(read(f"{prefix}/sample.csv")["dataset"])
        same_summary = summarize_audit(same)
        verify_match(same_summary, read(f"{prefix}/summary.json")["same_horizon"], label)
        diagnostics[label] = same_summary["nondefault_winners"]
        comparisons = evaluate_m4_policy(pilot, next_horizon)["paired_comparisons"]
        verify_match(comparisons, read(f"{prefix}/policy.json")["paired_comparisons"], label)
        for short, key in (("Rank", "within_family_rank_minus_pooled_rank"),
                           ("Paired", "paired_diagnostic_gain_minus_always_tune")):
            row = comparisons[key]
            cells[label + short] = estimate_text(row["mean_mase_reduction"], row["series_bootstrap_95"])
    for label, cohort in cohorts.items():
        cells[label + "Size"] = len(cohort)
    if len(set.union(*cohorts.values())) != sum(map(len, cohorts.values())):
        raise ValueError("M4 cohort overlap")
    for label, row in diagnostics.items():
        cells[label + "N"] = row["splits"]
        for key, delta in (("Full", row["matched_minus_pooled_auroc"]),
                           ("Without", row["omit_selected_family_default_from_rank"]["matched_minus_pooled_auroc"])):
            cells[label + key] = estimate_text(delta["estimate"], delta["dataset_bootstrap_95"])

    pmlb = read("pmlb_policy_verified/summary.json")
    score = read("pmlb_policy_verified/scores.parquet")
    grids = {}
    for budget in (1, 2, 4):
        report = audit_selection(score.loc[score["setting"].le(budget)]).assign(problem_type="classification")
        grids[budget] = report
        counts = strict_policy(report)
        verify_match(counts, pmlb["by_nondefault_budget"][str(budget)], f"PMLB budget {budget}")
        cells[f"PmlbB{budget}Clear"] = counts["clear"]
        cells[f"PmlbB{budget}Loss"] = counts["clear_but_loses"]
    primary = pmlb["by_nondefault_budget"]["4"]
    fixed = fixed_winner_sensitivity(grids[1], grids[4])
    verify_match(fixed, pmlb["nested_grid_fixed_winner"], "PMLB nested")
    extra = read("pmlb_policy_verified/imputation_sensitivity_scores.parquet")
    sensitivity = strict_policy(audit_selection(pd.concat([score, extra], ignore_index=True))
                                .assign(problem_type="classification"))
    verify_match(sensitivity, read("pmlb_policy_verified/imputation_sensitivity.json"), "PMLB imputation")
    for name, stats in (("Pmlb", primary), ("Imputed", sensitivity)):
        low, high = stats["clear_but_loses_fraction_dataset_bootstrap_95"]
        cells.update({
            name + "Datasets": stats["datasets"], name + "Splits": stats["splits"],
            name + "Clear": stats["clear"], name + "Loss": stats["clear_but_loses"],
            name + "Rate": f'{100 * stats["clear_but_loses"] / stats["clear"]:.1f}\\%',
            name + "CI": f"[{100 * low:.1f}\\%, {100 * high:.1f}\\%]",
        })
    cells.update({
        "PmlbMaterial": primary["clear_but_loses_by_at_least_one_percent"],
        "PmlbFixed": fixed["same_winner"], "PmlbFlips": fixed["strict_rank_flips"],
        "PmlbTaskClear": primary["task_level_majority_rule"]["majority_strict_rank_clear"],
        "PmlbTaskLoss": primary["task_level_majority_rule"]["majority_clear_but_mean_loss"],
    })
    final = read("m5_selection_final/evaluation.parquet")
    m5 = read("m5_selection_final/summary.json")
    rebuilt, _ = assess_policies(read("m5_selection_final/calibration.parquet"), final)
    verify_match(rebuilt, m5, "M5")
    changes = final.loc[final["changed"]]
    positive_gain = changes["default_loss"] - changes["tuned_loss"]
    clear = changes["observed_pooled_rank_without_default"].lt(0.5)
    exploratory = {
        "changed_decisions": len(changes), "favorable_pooled": int(clear.sum()),
        "favorable_pooled_and_negative_gain": int((clear & positive_gain.lt(-TOLERANCE)).sum()),
        "auroc_without_default": {
            name: roc_auc_score(positive_gain.gt(TOLERANCE), -changes[column])
            for name, column in (("pooled", "observed_pooled_rank_without_default"),
                                 ("within_family", "observed_family_rank_without_default"))
        },
    }
    verify_match(exploratory, m5["exploratory_same_block"], "M5 exploratory")
    for key, value in exploratory.items():
        if key != "auroc_without_default":
            cells["MFive" + key] = f"{value:,}"
    for key, value in exploratory["auroc_without_default"].items():
        cells["MFive" + key] = f"{value:.3f}"
    for key, value in m5["mean_rmsse"].items():
        cells["Rmsse" + key] = f"{value:.4f}"
    cells.update({
        "MFiveSeries": f'{m5["series"]:,}', "MFiveProducts": m5["products"],
        "MFiveDifference": estimate_text(m5["primary"]["mean_rmsse_reduction"], m5["primary"]["product_bootstrap_95"], 5),
        "MFiveRelative": f'{100 * m5["primary"]["relative_reduction"]:.2f}\\%',
        "MFiveOriginWins": sum(value > 0 for value in m5["primary"]["mean_reduction_by_origin"].values()),
    })
    warning = read("rank_warning/summary.json")
    forecasts = read("rank_warning/predictions.parquet")
    for key, label in (("tabrepo_holdout", "WarningTab"), ("m4_replication", "WarningMFour"),
                       ("m5_evaluation", "WarningMFive")):
        subset = forecasts.loc[forecasts["benchmark"].eq(key)]
        row = compare(subset, subset["baseline_risk"].to_numpy(), subset["geometry_risk"].to_numpy())
        verify_match(row, warning[key], label)
        cells[label + "Base"] = f'{row["baseline_auroc"]:.3f}'
        cells[label + "Model"] = f'{row["geometry_auroc"]:.3f}'
        cells[label + "Delta"] = estimate_text(row["delta_auroc"]["estimate"], row["delta_auroc"]["dataset_bootstrap_95"])
    cells["WarningTrain"] = warning["training_datasets"]
    cells["WarningHoldout"] = warning["tabrepo_holdout"]["clusters"]
    finance = read("reference_audit_public/summary.json")
    clear_total, loss_total = 0, 0
    for region, expected in finance["regions"].items():
        table = read(f"reference_audit_public/{region}.csv")
        paired = paired_counts(table.loc[table["protocol"].eq("walk_forward")], "equal_weight_gain")
        verify_match(paired, expected["walk_forward"]["equal_weight"], region)
        clear_total += paired["clear"]
        loss_total += paired["clear_but_loses"]
    cells.update({"FinanceClear": clear_total, "FinanceLoss": loss_total})
    ucr, ucr_tasks = summarize_ucr(read("ucr_policy_primary/scores.parquet"))
    verify_match(ucr, read("ucr_policy_primary/summary.json"), "UCR")
    saved_tasks = read("ucr_policy_primary/dataset_decisions.csv")
    pd.testing.assert_frame_equal(ucr_tasks, saved_tasks, check_exact=False, rtol=1e-10, atol=1e-12)
    groups = ucr_tasks.groupby("source_group")[["clear", "reversal"]].sum()
    remaining = groups.sum() - groups
    leave_one_out = remaining["reversal"].div(remaining["clear"].where(remaining["clear"].gt(0))).dropna()
    cells.update({
        "UcrTasks": ucr["datasets"], "UcrSources": ucr["source_groups"],
        "UcrClear": ucr["clears"], "UcrReversals": ucr["reversals"],
        "UcrRate": f'{100 * ucr["rate"]:.1f}\\%',
        "UcrInterval": "[{:.1f}\\%, {:.1f}\\%]".format(*(100 * p for p in ucr["source_bootstrap_95"])),
        "UcrAnyLoss": ucr["any_loss_reversals"],
        "UcrSplitClear": ucr["strictly_above_median_split_decisions"],
        "UcrSplitLoss": ucr["strictly_above_median_split_losses"],
        "UcrGate": "met" if ucr["passes_gate"] else "missed",
        "UcrMeanLoss": f'{-100 * ucr["mean_gain_among_material_reversals"]:.2f}',
        "UcrReversalSources": ucr_tasks.loc[ucr_tasks["reversal"], "source_group"].nunique(),
        "UcrLeaveSourceOut": f"{100 * leave_one_out.min():.1f}\\% to {100 * leave_one_out.max():.1f}\\%",
    })
    arena_path = "tabarena_policy_primary"
    arena = read(f"{arena_path}/summary.json")
    read(f"{arena_path}/protocol.json")
    for condition, prefix in (("primary", "Arena"), ("expanded_budget", "ArenaWide"),
                              ("classical_only", "ArenaClassical")):
        splits = read(f"{arena_path}/{condition}_splits.parquet")
        screened = splits.loc[~splits["dataset"].isin(arena["overlapping_names"])]
        for cohort, rows in (("all", splits), ("screened", screened)):
            stats, _ = summarize_tasks(rows)
            verify_match(stats, arena["results"][condition][cohort], f"TabArena/{condition}/{cohort}")
            suffix = "All" if cohort == "all" else ""
            cells.update({
                prefix + suffix + "Tasks": stats["datasets"],
                prefix + suffix + "Clears": stats["rank_clears"],
                prefix + suffix + "Loss": stats["material_reversals"],
                prefix + suffix + "AnyLoss": stats["clear_but_worse_any_size"],
                prefix + suffix + "Rate": f'{100 * stats["reversal_rate"]:.1f}\\%',
                prefix + suffix + "CI": "[{:.1f}\\%, {:.1f}\\%]".format(
                    *(100 * bound for bound in stats["dataset_bootstrap_95"])),
            })
    primary_arena = arena["results"]["primary"]["screened"]
    arena_gate = (primary_arena["datasets"] >= 25 and primary_arena["reversal_rate"] >= 0.15
                  and primary_arena["dataset_bootstrap_95"][0] > 0.10)
    verify_match(arena_gate, arena["passes_gate"], "TabArena primary gate")
    cells["ArenaGate"] = "met" if arena_gate else "missed"

    budget_path = "budget_rank_identified"
    budget = read(f"{budget_path}/summary.json")
    read(f"{budget_path}/protocol.json")
    aggregation = {}
    for condition, prefix in (("tabrepo", "BudgetRepo"), ("arena", "BudgetArena"),
                              ("arena_large", "BudgetArenaLarge")):
        splits = read(f"{budget_path}/{condition}.parquet")
        report = summarize_budget_rank(splits)
        verify_match(report, budget["results"][condition]["all"], f"budget/{condition}/all")
        if condition != "tabrepo":
            screened = splits.loc[~splits["dataset"].isin(budget["overlapping_names"])]
            report = summarize_budget_rank(screened)
            verify_match(report, budget["results"][condition]["screened"], f"budget/{condition}/screened")
        if condition == "tabrepo":
            aggregation["tabrepo"] = from_budget(splits)
        elif condition == "arena":
            aggregation["arena_screened"] = from_budget(screened)
        for suffix, field in (("Splits", "splits"), ("Worse", "worse"), ("Opposite", "opposite"),
                              ("Cross", "cross_default"), ("Material", "material_opposite"),
                              ("Changed", "changed"), ("Ambiguous", "strictly_opposite_signs_possible"),
                              ("Affected", "affected_tasks"), ("Flips", "favorable_flip_worse")):
            cells[prefix + suffix] = report[field]
        lower, upper = report["dataset_bootstrap_95"]
        cells[prefix + "Interval"] = (
            f'{100 * report["task_weighted_rate"]:.1f}\\% '
            f'[{100 * lower:.1f}\\%, {100 * upper:.1f}\\%]'
        )
        if condition != "arena_large":
            prefixes = read(f"{budget_path}/{condition}_permuted.parquet")
            rates = prefixes.groupby("draw")["opposite"].agg(["size", "sum"])
            if len(rates) != 16 or not rates["size"].eq(report["splits"]).all():
                raise ValueError(f"Incomplete prefix sensitivity for {condition}")
            cells[prefix + "Prefix"] = f'{rates["sum"].min()} to {rates["sum"].max()}'

    adaptive_path = "adaptive_ucr_verified"
    adaptive_saved = read(f"{adaptive_path}/summary.json")
    read(f"{adaptive_path}/protocol.json")
    adaptive_ledger = read(f"{adaptive_path}/ledger.parquet")
    adaptive, decisions = audit_adaptive_rank(adaptive_ledger)
    pd.testing.assert_frame_equal(decisions, read(f"{adaptive_path}/decisions.parquet"))
    verify_match(adaptive, adaptive_saved["results"], "adaptive/UCR")
    matched = compare_matched_search(adaptive_ledger)
    verify_match(matched, read(f"{adaptive_path}/matched.json"), "adaptive/UCR/equal-budget")
    aggregation["ucr_equal_budget"] = aggregate(paired_rows(adaptive_ledger))
    verify_match(aggregation, read("rank_aggregation_verified/summary.json"), "dataset-level rank aggregation")
    for condition, prefix in (("tabrepo", "AggregateRepo"), ("arena_screened", "AggregateArena"),
                              ("ucr_equal_budget", "AggregateUcr")):
        stats = aggregation[condition]
        cells[prefix + "Compared"] = stats["mean_loss_differs"]
        cells[prefix + "Opposite"] = stats["lower_rank_higher_loss"] + stats["higher_rank_lower_loss"]
    for method, prefix in (("random", "AdaptiveRandom"), ("gp_ucb", "AdaptiveGp")):
        stats = adaptive["methods"][method]
        for suffix, key in (("Folds", "folds"), ("Worse", "worse"), ("Opposite", "opposite"),
                            ("Cross", "cross_default"), ("Material", "material"), ("Flips", "median_flip")):
            cells[prefix + suffix] = stats[key]
        cells[prefix + "CI"] = "{:.1f}\\% [{:.1f}\\%, {:.1f}\\%]".format(
            *(100 * x for x in (stats["rate"], *stats["interval"])))
    cells.update({
        "AdaptiveTasks": adaptive["datasets"], "AdaptiveGroups": adaptive["source_groups"],
        "AdaptiveFits": f'{adaptive["fitted_models"]:,}', "AdaptiveMinutes": f'{adaptive_saved["wall_seconds"] / 60:.1f}',
        "AdaptiveMatchedWrong": matched["contradiction"],
        "AdaptiveMatchedDifferent": matched["gp_worse"] + matched["random_worse"],
        "AdaptiveMatchedMaterial": matched["material"],
        "AdaptiveMatchedGpWrong": matched["gp_worse_looks_better"],
        "AdaptiveMatchedRandomWrong": matched["random_worse_looks_better"],
        "AdaptiveMatchedCI": "{:.1f}\\% [{:.1f}\\%, {:.1f}\\%]".format(
            *(100 * x for x in (matched["rate"], *matched["interval"]))),
        "AdaptiveDifference": "{:+.1f} pp [{:+.1f}, {:+.1f}]".format(
            *(100 * x for x in (adaptive["rate_difference"], *adaptive["difference_interval"]))),
    })
    panel_path = "panel_rank_final"
    panel_summary = read(f"{panel_path}/summary.json")
    read(f"{panel_path}/protocol.json")
    for condition, prefix in (("ucr", "PanelUcr"), ("arena_low", "PanelArenaLow"),
                              ("arena_high", "PanelArenaHigh")):
        result = summarize_panel_ranks(read(f"{panel_path}/{condition}.parquet"))
        verify_match(result, panel_summary[condition], f"overlapping rank records/{condition}")
        cells.update({
            prefix + "Changed": result["changed_winners"],
            prefix + "Exact": result["exact"]["identified"],
            prefix + "Ambiguous": result["exact"]["both_strict_signs_possible"],
            prefix + "Cross": result["cross_membership_only"]["identified"],
            prefix + "Rounded": result["rounded_5pct"]["identified"],
        })
    output.mkdir(parents=True, exist_ok=True)
    macros = ["% Generated by python -m src.multitrial.build_submission_evidence.",
              r"\newcommand{\Evidence}[1]{\csname evidence@#1\endcsname}"]
    macros.extend(rf"\expandafter\def\csname evidence@{key}\endcsname{{{value}}}" for key, value in cells.items())
    (output / "evidence_values.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    (output / "evidence_manifest.json").write_text(
        json.dumps({"input_sha256": source_hashes, "manuscript_values": cells}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_disagreement(tab_counts, primary, sensitivity, output / "policy_disagreement.pdf")
    plot_ucr_gains(ucr_tasks, output / "ucr_policy_gains.pdf")
    print(f"Recomputed manuscript evidence from {len(source_hashes)} saved inputs.", flush=True)


def plot_disagreement(tab: dict, primary: dict, sensitivity: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.1), layout="constrained")
    for index, stats in enumerate((tab, primary, sensitivity)):
        loss, clear = stats["clear_but_loses"], stats["clear"]
        estimate = 100 * loss / clear
        lo, hi = (100 * bound for bound in stats["clear_but_loses_fraction_dataset_bootstrap_95"])
        ax.errorbar(estimate, index, xerr=[[estimate - lo], [hi - estimate]], fmt="o",
                    color="#245883" if index < 2 else "#94704a", capsize=3, linewidth=1.5)
        ax.text(hi + 1.0, index, f"{loss}/{clear}", fontsize=9, va="center")
    ax.set_yticks([0, 1, 2], ["TabRepo", "PMLB primary", "PMLB with imputation"])
    ax.set(xlim=(0, 43), ylim=(2.55, -0.55), xlabel="Above-median selections losing to the default-only policy (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(path)
    plt.close(fig)


def plot_ucr_gains(tasks: pd.DataFrame, path: Path) -> None:
    ordered = tasks.sort_values("total_gain", ignore_index=True)
    fig, ax = plt.subplots(figsize=(6.5, 2.15), layout="constrained")
    for clear, label, color in ((False, "Rank rule did not clear", "#929aa1"),
                                (True, "Rank rule cleared", "#245883")):
        subset = ordered.loc[ordered["clear"].eq(clear)]
        ax.scatter(subset.index + 1, 100 * subset["total_gain"], color=color, label=label, s=13)
    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.axhline(-1, color="#994425", linestyle="--", linewidth=0.9, label="Material loss threshold")
    ax.set(xlabel="UCR datasets ordered by mean accuracy difference",
           ylabel="Accuracy gain (pp)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("Output"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.inputs, args.output)
