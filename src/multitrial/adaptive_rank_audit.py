"""Fit and audit matched random and validation-adaptive UCR searches."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.multitrial.budget_rank_audit import TOL, midrank
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS
from src.multitrial.ucr_policy_replication import prepare_task, representations, source_group

START, END = 5, 20
METHODS = ("random", "gp_ucb")


@dataclass(frozen=True)
class Candidate:
    family: str
    params: tuple
    point: tuple[float, float]


def candidate_pool() -> tuple[list[Candidate], tuple[int, ...]]:
    pool = []
    defaults = []
    exponents = (-4, -3, -2, -1, 0, 1, 2, 3)
    for family in ("raw_ridge", "spectral_ridge"):
        defaults.append(len(pool) + exponents.index(0))
        pool.extend(Candidate(family, (10.0 ** exponent,), ((exponent + 4) / 7, 0.0))
                    for exponent in exponents)
    neighbors = (1, 3, 5, 7)
    defaults.append(len(pool))
    pool.extend(Candidate("euclidean_knn", (k, weight), (i / 3, float(j)))
                for (i, k), (j, weight) in product(enumerate(neighbors), enumerate(("uniform", "distance"))))
    leaves = (1, 2, 4, 8)
    features = ("sqrt", 0.35, 0.65, 1.0)
    defaults.append(len(pool))
    pool.extend(Candidate("summary_extra_trees", (leaf, feat), (i / 3, j / 3))
                for (i, leaf), (j, feat) in product(enumerate(leaves), enumerate(features)))
    return pool, tuple(defaults)


def search_orders(pool, defaults, eligible, rng, validate) -> dict[str, list[int]]:
    """Generate orders with an objective exposing validation scores only."""
    shuffled = rng.permutation([i for i in eligible if i not in defaults]).tolist()
    prefix = [*defaults, *shuffled[:START]]
    random = [*defaults, *shuffled[:END]]
    adaptive = prefix.copy()
    locations = np.asarray([candidate.point for candidate in pool])
    families = np.asarray([candidate.family for candidate in pool])
    distance = np.sum((locations[:, None, :] - locations[None, :, :]) ** 2, axis=-1)
    kernel = np.exp(-distance / (2 * 0.45 ** 2)) * (families[:, None] == families)
    while len(adaptive) < len(defaults) + END:
        unseen = [i for i in shuffled if i not in adaptive]
        observed = np.asarray([validate(i) for i in adaptive])
        baseline = observed.mean()
        scale = max(observed.std(), 0.02)
        prior = kernel[np.ix_(adaptive, adaptive)] + 0.05 * np.eye(len(adaptive))
        cross = kernel[np.ix_(adaptive, unseen)]
        factor = cho_factor(prior)
        mean = cross.T @ cho_solve(factor, (observed - baseline) / scale)
        variance = 1 - np.sum(cross * cho_solve(factor, cross), axis=0)
        adaptive.append(unseen[int(np.argmax(mean + np.sqrt(np.maximum(variance, 0))))])
    for index in dict.fromkeys(random + adaptive):
        validate(index)
    return {"random": random, "gp_ucb": adaptive}


def eligible_candidates(pool: list[Candidate], train_size: int) -> list[int]:
    return [index for index, config in enumerate(pool)
            if config.family != "euclidean_knn" or config.params[0] <= train_size]


def make_model(candidate: Candidate, seed: int):
    if candidate.family.endswith("_ridge"):
        return make_pipeline(StandardScaler(), RidgeClassifier(alpha=candidate.params[0]))
    if candidate.family == "euclidean_knn":
        k, weights = candidate.params
        return KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=1)
    leaf, features = candidate.params
    return ExtraTreesClassifier(n_estimators=48, min_samples_leaf=leaf, max_features=features,
                                n_jobs=1, random_state=seed)


def fit_task(name: str, path: Path) -> tuple[list[dict], str | None, int]:
    prepared, reason = prepare_task(name, path)
    if prepared is None:
        return [], reason, 0
    x, y, test, target, splits = prepared
    dev, heldout = representations(x), representations(test)
    pool, defaults = candidate_pool()
    rows, fitted = [], 0
    for fold, (train, val) in enumerate(splits):
        seed = AUDIT_SEED + fold
        eligible = eligible_candidates(pool, len(train))
        models, validation = {}, {}

        def validate(index):
            if index not in models:
                config = pool[index]
                array = dev[config.family]
                model = make_model(config, seed)
                model.fit(array[train], y[train])
                validation[index] = float(np.mean(model.predict(array[val]) == y[val]))
                models[index] = model
            return validation[index]

        # Freeze both proposal schedules before any test prediction.
        orders = search_orders(pool, defaults, eligible, np.random.default_rng(seed), validate)
        test_scores = {i: float(np.mean(model.predict(heldout[pool[i].family]) == target))
                       for i, model in models.items()}
        for method, order in orders.items():
            for step, index in enumerate(order):
                rows.append({"dataset": name, "split": fold, "method": method, "position": step,
                             "candidate": index, "default": index in defaults, "train_size": len(train),
                             "validation": validation[index], "test": test_scores[index]})
        fitted += len(models)
    return rows, None, fitted


def audit(ledger: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    pool, default_ids = candidate_pool()
    records = []
    for (dataset, split), fold in ledger.groupby(["dataset", "split"]):
        panels = {key: arm.sort_values("position") for key, arm in fold.groupby("method")}
        if set(panels) != set(METHODS):
            raise ValueError("Missing search arm")
        claims = fold[["candidate", "validation", "test"]].drop_duplicates()
        if claims["candidate"].duplicated().any() or fold["train_size"].nunique() != 1:
            raise ValueError("Conflicting shared-fit data")
        scores = claims.set_index("candidate")["validation"].to_dict()
        replay = search_orders(pool, default_ids, eligible_candidates(pool, int(fold["train_size"].iloc[0])),
                               np.random.default_rng(AUDIT_SEED + split), scores.__getitem__)
        prefix_predictions = []
        for method, arm in panels.items():
            defaults = arm[arm["default"]]
            if (len(arm) != len(defaults) + END or arm["candidate"].duplicated().any()
                    or arm.iloc[len(defaults):]["default"].any() or arm["candidate"].tolist() != replay[method]
                    or defaults["candidate"].tolist() != list(default_ids)):
                raise ValueError("Invalid nested ledger")
            baseline = (defaults.sort_values(["validation", "candidate"], ascending=[False, True])
                        .iloc[0]["test"])
            small = arm.iloc[:len(defaults) + START]
            prefix_predictions.append(small[["candidate", "validation", "test"]].to_numpy())

            def winner(grid):
                return grid.sort_values(["validation", "default", "candidate"], ascending=[False, False, True]).iloc[0]

            old, new = winner(small), winner(arm)
            ref = arm["test"].to_numpy()
            r0, r1 = midrank(small["test"].to_numpy(), old["test"]), midrank(ref, new["test"])
            anchored = midrank(ref, old["test"])
            worse = new["test"] < old["test"] - TOL
            reversal = worse and r1 < r0 - TOL
            if worse and r1 < anchored - TOL:
                raise ValueError("Common-reference rank contradicted accuracy")
            records.append({
                "dataset": dataset, "split": split, "method": method, "worse": worse, "opposite": reversal,
                "material": reversal and old["test"] - new["test"] >= 0.01 - TOL,
                "cross_default": reversal and old["test"] >= baseline - TOL and new["test"] < baseline - TOL,
                "median_flip": reversal and r0 >= 0.5 and r1 < 0.5,
                "small_validation": old["validation"], "large_validation": new["validation"],
                "small_test": old["test"], "large_test": new["test"],
            })
        np.testing.assert_array_equal(*prefix_predictions)
    rows = pd.DataFrame(records)
    rates = rows.groupby(["dataset", "method"])["opposite"].mean().unstack()
    clusters = rates.assign(source=rates.index.map(source_group)).groupby("source")
    totals = clusters[list(METHODS)].sum().to_numpy()
    sizes = clusters.size().to_numpy()
    rng = np.random.default_rng(AUDIT_SEED)
    draws = rng.integers(len(sizes), size=(BOOTSTRAP_DRAWS, len(sizes)))
    boot = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1, keepdims=True)
    stats = {}
    for index, method in enumerate(METHODS):
        part = rows[rows["method"].eq(method)]
        stats[method] = {
            "folds": len(part), "worse": int(part["worse"].sum()), "opposite": int(part["opposite"].sum()),
            "material": int(part["material"].sum()), "cross_default": int(part["cross_default"].sum()),
            "median_flip": int(part["median_flip"].sum()),
            "affected": int(part.groupby("dataset")["opposite"].any().sum()),
            "rate": float(rates[method].mean()), "interval": np.quantile(boot[:, index], [0.025, 0.975]).tolist(),
        }
    diff = rates["gp_ucb"] - rates["random"]
    return {
        "datasets": len(rates), "source_groups": len(sizes), "methods": stats,
        "rate_difference": float(diff.mean()),
        "difference_interval": np.quantile(boot[:, 1] - boot[:, 0], [0.025, 0.975]).tolist(),
        "fitted_models": int(ledger.drop_duplicates(["dataset", "split", "candidate"]).shape[0]),
    }, rows


def run(inputs: Path, output: Path) -> None:
    cohort = json.loads((inputs / "cohort.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    pool, defaults = candidate_pool()
    protocol = {
        "cohort": cohort, "pool": [vars(arm) for arm in pool], "defaults": defaults,
        "trial_budgets_beyond_defaults": [START, END],
        "methods": METHODS, "seed": AUDIT_SEED,
        "primary": "5 to 20 proposals beyond the defaults; worse accuracy and lower own-grid midrank",
        "comparison": "Matched random versus GP-UCB; shared first 5. Validation objective only.",
        "inference": "Mean dataset-level fold rate; bootstrapped by known archive source groups.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    started, cpu_start = perf_counter(), process_time()

    def process(name):
        path = inputs / f"{name}.zip"
        rows, reason, count = fit_task(name, path)
        return name, rows, reason, count, hashlib.sha256(path.read_bytes()).hexdigest()

    ledger, failures, hashes, fitted = [], {}, {}, 0
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as pool_threads:
        for name, rows, reason, count, digest in pool_threads.map(process, cohort):
            hashes[name] = digest
            fitted += count
            if reason:
                failures[name] = reason
            ledger.extend(rows)
            print(f"{name}: {reason or str(count) + ' fits'}", flush=True)
    ledger = pd.DataFrame(ledger)
    result, decisions = audit(ledger)
    if fitted != result["fitted_models"]:
        raise ValueError("Fit count disagrees with trial ledger")
    ledger.to_parquet(output / "ledger.parquet", index=False)
    decisions.to_parquet(output / "decisions.parquet", index=False)
    summary = {"results": result, "input_sha256": hashes, "excluded": failures,
               "wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu_start}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
