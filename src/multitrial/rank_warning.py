"""Test whether validation-only information predicts a misleading future rank."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.multitrial.tabrepo_scores import load_tabrepo
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS, TOLERANCE, audit_selection, paired_rank_auc_difference


KEYS = ["dataset", "split"]
BASE = ["relative_validation_gain"]
FEATURES = BASE + ["default_percentile", "default_family_gap", "winner_margin", "family_share", "grid_size"]


def validation_features(scores: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptors without accessing a test-score column."""
    data = scores[[*KEYS, "family", "candidate", "default", "validation"]].copy()
    grouped = data.groupby(KEYS, observed=True)["validation"]
    data["default_percentile"] = (grouped.rank(ascending=False) - 0.5) / grouped.transform("size")
    order = data.sort_values(["validation", "default", "candidate"], ascending=[False, False, True])
    winners = order.drop_duplicates(KEYS).set_index(KEYS)
    runners_up = order.loc[order.duplicated(KEYS)].drop_duplicates(KEYS).set_index(KEYS)["validation"]
    defaults = data.loc[data["default"]]
    winner_defaults = defaults.set_index([*KEYS, "family"])[["validation", "default_percentile"]]
    result = winners[["family", "validation", "default"]].join(
        winner_defaults.rename(columns={"validation": "reference"}), on=[*KEYS, "family"]
    )
    spread = grouped.max() - grouped.min()
    scale = spread.where(spread > 0, 1.0)
    default_mean = defaults.groupby(KEYS, observed=True)["validation"].mean()
    result["relative_validation_gain"] = (result["validation"] - result["reference"]) / scale
    result["default_family_gap"] = (result["reference"] - default_mean) / scale
    result["winner_margin"] = (result["validation"] - runners_up) / scale
    family_sizes = data.groupby([*KEYS, "family"], observed=True).size().rename("family_size")
    size = grouped.size()
    result["family_share"] = result.join(family_sizes, on=[*KEYS, "family"])["family_size"] / size
    result["grid_size"] = np.log(size)
    return result.loc[~result["default"], FEATURES].reset_index()


def build_rows(scores: pd.DataFrame) -> pd.DataFrame:
    features = validation_features(scores)
    result = audit_selection(scores)
    result["misleading"] = result["pooled_loss_rank"].lt(0.5) & result["tuning_gain"].lt(-TOLERANCE)
    rows = features.merge(result[[*KEYS, "misleading"]], on=KEYS, validate="one_to_one")
    if "cluster" in scores:
        rows = rows.merge(scores[["dataset", "cluster"]].drop_duplicates(), on="dataset", validate="many_to_one")
    else:
        rows["cluster"] = rows["dataset"]
    return rows


def compare(rows: pd.DataFrame, baseline: np.ndarray, proposed: np.ndarray) -> dict:
    target = rows["misleading"].to_numpy()
    codes, groups = pd.factorize(rows["cluster"], sort=True)
    draws = np.random.default_rng(AUDIT_SEED).integers(len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
    delta = paired_rank_auc_difference(pd.DataFrame({
        "positive_tuning_gain": target, "pooled_loss_rank": -baseline, "matched_loss_rank": -proposed,
    }), codes, draws)
    return {
        "decisions": len(rows), "clusters": len(groups), "events": int(target.sum()),
        "baseline_auroc": float(roc_auc_score(target, baseline)),
        "geometry_auroc": float(roc_auc_score(target, proposed)),
        "baseline_average_precision": float(average_precision_score(target, baseline)),
        "geometry_average_precision": float(average_precision_score(target, proposed)),
        "delta_auroc": delta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabrepo", type=Path, required=True)
    parser.add_argument("--m4", type=Path, required=True)
    parser.add_argument("--m5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "event": "Validation winner differs from default, ranks in the better pooled test half, and loses to own default",
        "training": "TabRepo only, fixed 70% dataset split, standardized logistic regression C=1",
        "baseline": BASE, "geometry_model": FEATURES, "seed": AUDIT_SEED,
        "success": "On TabRepo holdout and M5, paired AUROC gain >=0.03 with positive lower 95% cluster-bootstrap bound",
        "secondary": "M4 replication cohort, no refitting on either forecasting benchmark",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    grid, _, _ = load_tabrepo(args.tabrepo)
    tab = build_rows(grid)
    train, heldout = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=AUDIT_SEED)
                          .split(tab, groups=tab["dataset"]))
    training = tab.iloc[train]
    evaluations = {"tabrepo_holdout": tab.iloc[heldout]}
    for name, path in (("m4_replication", args.m4), ("m5_evaluation", args.m5)):
        print(f"Building validation-only features for {name}...", flush=True)
        evaluations[name] = build_rows(pd.read_parquet(path))
    predictions = []
    report = {}
    models = []
    for columns in (BASE, FEATURES):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
        models.append((columns, model.fit(training[columns], training["misleading"])))
    for name, rows in evaluations.items():
        rules = [model.predict_proba(rows[columns])[:, 1] for columns, model in models]
        report[name] = compare(rows, *rules)
        predictions.append(rows.assign(benchmark=name, baseline_risk=rules[0], geometry_risk=rules[1]))
    report["passes_primary_gate"] = all(
        report[name]["delta_auroc"]["estimate"] >= 0.03
        and report[name]["delta_auroc"]["dataset_bootstrap_95"][0] > 0
        for name in ("tabrepo_holdout", "m5_evaluation")
    )
    report["training_datasets"] = training["dataset"].nunique()
    report["input_sha256"] = {}
    for name, path in (("tabrepo", args.tabrepo), ("m4", args.m4), ("m5", args.m5)):
        with path.open("rb") as stream:
            report["input_sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    pd.concat(predictions, ignore_index=True).to_parquet(args.output / "predictions.parquet", index=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved rank-warning experiment to {args.output}", flush=True)


if __name__ == "__main__":
    main()
