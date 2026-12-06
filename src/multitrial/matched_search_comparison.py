"""Compare winners from different search procedures at the same budget."""

import numpy as np
import pandas as pd

from src.multitrial.budget_rank_audit import TOL, midrank
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS
from src.multitrial.ucr_policy_replication import source_group


def paired_rows(ledger: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (dataset, split), fold in ledger.groupby(["dataset", "split"]):
        matched = fold[["candidate", "test"]].drop_duplicates()
        if matched["candidate"].duplicated().any():
            raise ValueError("Shared fits have inconsistent test scores")
        common = matched["test"].to_numpy()
        outcomes = {}
        for arm, rows in fold.groupby("method"):
            winner = rows.sort_values(["validation", "default", "candidate"],
                                      ascending=[False, False, True]).iloc[0]
            score = winner["test"]
            outcomes[arm] = (score, midrank(rows["test"].to_numpy(), score), midrank(common, score))
        gp, random = outcomes["gp_ucb"], outcomes["random"]
        delta = gp[0] - random[0]
        own = gp[1] - random[1]
        shared = gp[2] - random[2]
        gp_worse, random_worse = delta < -TOL, delta > TOL
        contradiction = (gp_worse and own < -TOL) or (random_worse and own > TOL)
        if (gp_worse and shared <= TOL) or (random_worse and shared >= -TOL):
            raise ValueError("Loss and common-panel ordering contradict")
        records.append((dataset, split, gp_worse, random_worse, contradiction,
                        gp_worse and own < -TOL, random_worse and own > TOL,
                        contradiction and abs(delta) >= 0.01 - TOL, shared, -delta))
    return pd.DataFrame(records, columns=[
        "dataset", "split", "gp_worse", "random_worse", "contradiction",
        "gp_worse_looks_better", "random_worse_looks_better", "material", "rank_change", "loss_change",
    ])


def compare(ledger: pd.DataFrame) -> dict:
    results = paired_rows(ledger)
    by_task = results.groupby("dataset")["contradiction"].mean()
    groups = by_task.groupby(by_task.index.map(source_group)).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(AUDIT_SEED)
    sample = groups[rng.integers(len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))].sum(axis=1)
    return {
        "folds": len(results), "tasks": len(by_task), "affected": int(by_task.gt(0).sum()),
        **{key: int(results[key].sum()) for key in results.select_dtypes(include=bool)},
        "rate": float(by_task.mean()),
        "interval": np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975]).tolist(),
    }
