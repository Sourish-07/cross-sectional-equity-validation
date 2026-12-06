"""Refit fixed tuning grids on a second corpus and audit a default-only policy."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.multitrial.rank_replay_metrics import dataset_policy_decisions, summarize_tabular
from src.multitrial.selection_audit import AUDIT_SEED, audit_selection


# Curated real-data candidates after excluding known TabRepo names and aliases,
# related representations, deprecated tasks, and synthetic generators.
DATASETS = (
    "analcatdata_germangss", "analcatdata_lawsuit", "auto_insurance_symboling", "biomed",
    "breast_cancer_wisconsin_diagnostic", "bupa", "clean2", "coil2000",
    "congressional_voting_records", "dermatology", "ecoli", "haberman", "heart_disease_cleveland",
    "horse_colic_outcome", "ionosphere", "irish", "movement_libras", "penguins", "prnn_crabs",
    "profb", "saheart", "sonar", "spectf", "vowel",
)
GRIDS = {
    "logistic": ("C", (1.0, 0.01, 0.1, 10.0, 100.0)),
    "random_forest": ("min_samples_leaf", (1, 2, 4, 8, 16)),
    "extra_trees": ("min_samples_leaf", (1, 2, 4, 8, 16)),
    "hist_gradient_boosting": ("max_leaf_nodes", (31, 3, 7, 15, 63)),
}
PROVENANCE_EXCLUSIONS = {
    "biomed": "Observation and hospital identifiers with uncertain grouping",
    "horse_colic_outcome": "Post-treatment attributes in the released feature table",
    "movement_libras": "Repeated subjects without a subject identifier",
    "profb": "Final game scores are inputs",
}


def partitions(features: pd.DataFrame, target: np.ndarray, groups: np.ndarray | None = None) -> list:
    # Keep repeated feature vectors together even when their labels disagree.
    if groups is None:
        groups = pd.util.hash_pandas_object(features, index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=AUDIT_SEED)
    blocks = [test for _, test in splitter.split(features, target, groups)]
    classes = np.unique(target)
    partitions = []
    for i in range(3):
        test, validation = blocks[i], blocks[i + 1]
        train = np.concatenate([block for j, block in enumerate(blocks) if j not in (i, i + 1)])
        parts = (train, validation, test)
        if all(np.array_equal(np.unique(target[idx]), classes) for idx in parts):
            partitions.append(parts)
    return partitions


def fit_grid(name: str, data: pd.DataFrame, *, impute_missing: bool = False) -> tuple[list[dict], str | None]:
    if name in PROVENANCE_EXCLUSIONS:
        return [], PROVENANCE_EXCLUSIONS[name]
    features = data.drop(columns="target")
    groups = None
    if name == "clean2":
        groups = features.pop("molecule_name").to_numpy()
        features = features.drop(columns="conformation_name")
    elif name == "vowel":
        groups = features.pop("Speaker Number").to_numpy()
        features = features.drop(columns="Train or Test")
    elif name == "prnn_crabs":
        features = features.drop(columns="index")
    target = data["target"].to_numpy()
    if not np.isfinite(target).all():
        return [], "Nonfinite target"
    missing = not np.isfinite(features.to_numpy()).all()
    if missing and not impute_missing:
        return [], "Nonfinite table"
    if missing:
        features = features.replace([np.inf, -np.inf], np.nan)
    if data["target"].value_counts().min() < 15:
        return [], "Smallest class has fewer than 15 rows"
    splits = partitions(features, target, groups)
    if len(splits) != 3:
        return [], "Grouped split lost at least one class"
    constructors = {
        "logistic": lambda params, seed: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, **params)),
        "random_forest": lambda params, seed: RandomForestClassifier(n_estimators=64, random_state=seed, **params),
        "extra_trees": lambda params, seed: ExtraTreesClassifier(n_estimators=64, random_state=seed, **params),
        "hist_gradient_boosting": lambda params, seed: HistGradientBoostingClassifier(random_state=seed, **params),
    }
    classes = np.unique(target)
    records = []
    for split, (train, validation, test) in enumerate(splits):
        for family, (parameter, values) in GRIDS.items():
            for setting, value in enumerate(values):
                model = constructors[family]({parameter: value}, AUDIT_SEED + split)
                if missing:
                    model = make_pipeline(SimpleImputer(strategy="median"), model)
                model.fit(features.iloc[train], target[train])
                records.append(dict(
                    dataset=name, split=split, family=family, candidate=f"{family}_{setting}",
                    default=setting == 0, setting=setting,
                    validation=-log_loss(target[validation], model.predict_proba(features.iloc[validation]), labels=classes),
                    test=-log_loss(target[test], model.predict_proba(features.iloc[test]), labels=classes),
                ))
    return records, None


def fixed_winner_sensitivity(small: pd.DataFrame, large: pd.DataFrame) -> dict:
    paired = small.merge(large, on=["dataset", "split"], suffixes=("_small", "_large"), validate="one_to_one")
    same = paired["candidate_small"].eq(paired["candidate_large"])
    fixed = paired.loc[same]
    for score in ("winner_test", "default_policy_test"):
        if not fixed[f"{score}_small"].eq(fixed[f"{score}_large"]).all():
            raise ValueError("The nested audit unexpectedly changed fixed test scores")
    old = fixed["winner_test_small"].gt(fixed["test_median_small"])
    new = fixed["winner_test_large"].gt(fixed["test_median_large"])
    return {"same_winner": len(fixed), "strict_rank_flips": int(old.ne(new).sum())}


def run(inputs: Path, tabrepo: Path, output: Path) -> None:
    def normalized(name):
        return re.sub(r"[^a-z0-9]", "", name.lower())

    ref_names = set(pd.read_csv(tabrepo, usecols=["dataset"])["dataset"].map(normalized))
    if ref_names.intersection(map(normalized, DATASETS)):
        raise ValueError("Named dataset overlap with TabRepo")
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "pmlb_commit": (inputs / "commit.txt").read_text().strip(), "datasets": DATASETS,
        "seed": AUDIT_SEED, "grids_default_first": GRIDS, "tree_ensemble_size": 64,
        "provenance_exclusions": PROVENANCE_EXCLUSIONS,
        "known_groups": "Molecules and speakers are split as units, and their IDs are removed from predictors.",
        "other_identifiers": "Crab specimen index removed.",
        "metric": "log loss", "fit": "three grouped partitions using 3/1/1 of five folds, with distinct test folds",
        "selection": "minimize validation log loss, prefer defaults, then lexical ID",
        "primary": "4 nondefault settings per family, among strict above-median test winners",
        "pass": "at least 18 datasets, strict-above-median loss rate >=15%, lower dataset-bootstrap bound >10%",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    records, exclusions, hashes = [], {}, {}
    with threadpool_limits(limits=1):
        for name in DATASETS:
            print(f"Fitting {name}", flush=True)
            path = inputs / f"{name}.tsv.gz"
            table = pd.read_csv(path, sep="\t")
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows, reason = fit_grid(name, table)
            records.extend(rows)
            if reason:
                exclusions[name] = reason
    table = pd.DataFrame(records)
    table.to_parquet(output / "scores.parquet", index=False)
    summaries, reports = {}, {}
    for budget in (1, 2, 4):
        scores = table.loc[table["setting"].le(budget)]
        evaluated = audit_selection(scores)
        evaluated["problem_type"] = "classification"
        strict = evaluated.assign(below_pooled_median=evaluated["winner_test"].le(evaluated["test_median"]))
        counts = summarize_tabular(strict)
        counts["below_or_equal_to_median"] = counts.pop("below_median")
        counts["task_level_majority_rule"] = dataset_policy_decisions(evaluated)
        summaries[str(budget)] = counts
        reports[budget] = evaluated
        evaluated.to_csv(output / f"budget_{budget}.csv", index=False)
    primary = summaries["4"]
    passes = (primary["datasets"] >= 18 and primary["clear"] > 0
              and primary["clear_but_loses"] / primary["clear"] >= 0.15
              and primary["clear_but_loses_fraction_dataset_bootstrap_95"][0] > 0.10)
    summary = {"by_nondefault_budget": summaries, "passes_primary_gate": bool(passes),
               "nested_grid_fixed_winner": fixed_winner_sensitivity(reports[1], reports[4]),
               "excluded_datasets": exclusions, "data_sha256": hashes}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tabrepo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.tabrepo, args.output)
