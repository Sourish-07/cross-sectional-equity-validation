"""Audit default-only model selection on a pinned contemporary benchmark."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.multitrial.pmlb_policy_replication import DATASETS
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS, audit_selection


RELEASE = "tabarena-2026-07-13"
MODELS = ("CatBoost", "ExtraTrees", "TabICLv2", "TabPFN-3")
TUNABLE = MODELS[:2]
ALIASES = {"coil2000insurancepolicies": "coil2000"}
MATERIAL = 0.01


def normalize(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return ALIASES.get(key, key)


def load_scores(inputs: Path) -> tuple[pd.DataFrame, dict]:
    catalog = json.loads((inputs / "results_checksums.json").read_text(encoding="utf-8-sig"))
    tables, hashes = [], {}
    for model in MODELS:
        file = inputs / f"{model}.parquet"
        key = f"artifacts/{RELEASE}/methods/{model}/results/model_results.parquet"
        data = file.read_bytes()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != catalog[key]:
            raise ValueError(f"Benchmark checksum mismatch: {model}")
        hashes[model] = {"path": key, "sha256": hashlib.sha256(data).hexdigest()}
        table = pd.read_parquet(file)
        if not (table["ta_name"].eq(model).all() and table["ta_suite"].eq(RELEASE).all()
                and table["method_type"].eq("config").all()):
            raise ValueError(f"Unexpected method or release: {model}")
        suffix = table["method"].str.extract(re.escape(model) + r"_(c1|r[1-9][0-9]*)_default_BAG_L1$", expand=False)
        if suffix.isna().any():
            raise ValueError(f"Unrecognized configuration identifiers: {model}")
        table["family"] = model
        table["default"] = suffix.eq("c1")
        table["index"] = suffix.str[1:].astype(int).where(~table["default"], 0)
        tables.append(table.rename(columns={"fold": "split", "method": "candidate"}))
    grid = pd.concat(tables, ignore_index=True)
    identity = grid[["dataset", "split", "metric", "problem_type"]].drop_duplicates()
    if identity.duplicated(["dataset", "split"]).any():
        raise ValueError("Inconsistent metrics across families")
    grid["validation"] = -grid["metric_error_val"]
    grid["test"] = -grid["metric_error"]
    if not np.isfinite(grid[["test", "validation"]]).all().all() or (grid[["test", "validation"]] > 0).any().any():
        raise ValueError("Nonfinite or non-loss metric")
    return grid, hashes


def summarize_tasks(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    frame = rows.assign(favorable=rows["winner_test"].gt(rows["test_median"]))
    tasks = frame.groupby("dataset", sort=True)[["favorable", "winner_test", "default_policy_test"]].mean()
    tasks["clear"] = tasks["favorable"].gt(0.5)
    tasks["relative_error"] = (tasks["default_policy_test"] - tasks["winner_test"]).div(
        -tasks["default_policy_test"].where(tasks["default_policy_test"].lt(0))
    )
    tasks["reversal"] = tasks["clear"] & tasks["relative_error"].ge(MATERIAL - 1e-12)
    # When the mean baseline error is exactly zero, any positive loss is worse
    # but its size cannot be judged on a relative scale.
    counts = tasks[["clear", "reversal"]].to_numpy()
    rng = np.random.default_rng(AUDIT_SEED)
    draws = counts[rng.integers(len(counts), size=(BOOTSTRAP_DRAWS, len(counts)))].sum(axis=1)
    draws = draws[draws[:, 0] > 0]
    interval = np.quantile(draws[:, 1] / draws[:, 0], [0.025, 0.975]).tolist() if len(draws) else None
    clear, reversal = int(tasks["clear"].sum()), int(tasks["reversal"].sum())
    return {
        "datasets": len(tasks), "splits": len(rows), "rank_clears": clear, "material_reversals": reversal,
        "rank_clears_with_zero_default_error": int((tasks["clear"] & tasks["default_policy_test"].eq(0)).sum()),
        "reversal_rate": reversal / clear if clear else None, "dataset_bootstrap_95": interval,
        "clear_but_worse_any_size": int((tasks["clear"] & tasks["winner_test"].lt(tasks["default_policy_test"] - 1e-12)).sum()),
        "strict_split_clears": int(frame["favorable"].sum()),
        "strict_split_clear_losses": int((frame["favorable"] & frame["total_gain"].lt(-1e-12)).sum()),
    }, tasks.reset_index()


def run(inputs: Path, prior: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "release": RELEASE, "families": MODELS, "primary_budget_per_tunable_family": 20,
        "tunable_families": TUNABLE, "anchors": "Both other families contribute their released default only",
        "sensitivity": ["full fixed 200-config budget", "classical models only"],
        "overlap": "screen prior TabRepo and PMLB names after punctuation folding and known aliases; no record-level disjointness claim",
        "primary": "at least 1% relative mean held-out native error increase in tasks with strictly favorable rank on >50% of folds",
        "gate": "At least 25 screened tasks, estimate >=15%, positive evidence for a rate above 10% at the lower 95% dataset-bootstrap bound",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    grid, hashes = load_scores(inputs)
    prior_names = set(pd.read_csv(prior, usecols=["dataset"])["dataset"].map(normalize))
    prior_names.update(map(normalize, DATASETS))
    overlap = set(grid.loc[grid["dataset"].map(normalize).isin(prior_names), "dataset"])
    conditions = (("primary", 20, MODELS), ("expanded_budget", 200, MODELS), ("classical_only", 20, TUNABLE))
    results = {}
    for label, budget, models in conditions:
        candidates = grid.loc[grid["family"].isin(models) & grid["index"].le(budget)]
        counts = candidates.groupby(["dataset", "split", "family"])["index"].agg(["size", "nunique"])
        expected = counts.index.get_level_values("family").isin(TUNABLE) * budget + 1
        if (not counts["size"].eq(expected).all() or not counts["nunique"].eq(expected).all()
                or not counts.groupby(level=["dataset", "split"]).size().eq(len(models)).all()):
            raise ValueError(f"Incomplete matched grid: {label}")
        splits = audit_selection(candidates)
        results[label] = {}
        for cohort, report in (("all", splits), ("screened", splits.loc[~splits["dataset"].isin(overlap)])):
            stats, tasks = summarize_tasks(report)
            results[label][cohort] = stats
            tasks.to_csv(output / f"{label}_{cohort}_tasks.csv", index=False)
        splits.to_parquet(output / f"{label}_splits.parquet", index=False)
    primary = results["primary"]["screened"]
    gate = (primary["datasets"] >= 25 and primary["reversal_rate"] is not None
            and primary["reversal_rate"] >= 0.15 and primary["dataset_bootstrap_95"] is not None
            and primary["dataset_bootstrap_95"][0] > 0.10)
    report = {"results": results, "passes_gate": bool(gate), "overlapping_names": sorted(overlap), "source_files": hashes}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tabrepo-splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.tabrepo_splits, args.output)
