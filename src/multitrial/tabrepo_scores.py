"""Load and filter score tables from the public TabRepo release."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.multitrial.selection_audit import SCORE_COLUMNS


def load_tabrepo(path: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    raw = pd.read_csv(path, usecols=[
        "dataset", "fold", "framework", "metric", "problem_type", "metric_error", "metric_error_val",
    ], dtype={"framework": "category"})
    dataset_metadata = raw[["dataset", "metric", "problem_type"]].drop_duplicates()
    if dataset_metadata["dataset"].duplicated().any():
        raise ValueError("Expected one task and metric per TabRepo dataset")
    raw_split_count = raw[["dataset", "fold"]].drop_duplicates().shape[0]

    # TabRepo uses AutoGluon c1 for the default setting. Include c2 and other
    # published settings in the natural grid, with c1 kept as the fixed comparator.
    metadata = raw["framework"].cat.categories.to_series().str.extract(
        r"^(?P<family>[^_]+)_(?P<tag>[cr][1-9][0-9]*)_BAG_L1$"
    )
    if metadata.isna().any().any():
        raise ValueError("Unrecognized TabRepo framework naming convention")

    scores = raw.rename(columns={"fold": "split", "framework": "candidate"}).join(metadata, on="candidate")
    scores["default"] = scores["tag"].eq("c1")
    scores["validation"] = -scores.pop("metric_error_val")
    scores["test"] = -scores.pop("metric_error")
    finite = np.isfinite(scores[["validation", "test"]]).all(axis=1)
    complete = scores.loc[finite].copy()
    eligible = complete.groupby(["dataset", "split", "family"], observed=True)["default"].transform("sum").eq(1)
    retained = complete.loc[eligible].copy()
    eligible = retained.groupby(["dataset", "split"], observed=True)["family"].transform("nunique").ge(2)
    retained = retained.loc[eligible]
    retained = retained[SCORE_COLUMNS + ["tag"]]
    return retained, {
        "input_rows": len(raw),
        "input_datasets": raw["dataset"].nunique(),
        "input_splits": raw_split_count,
        "nonfinite_rows": int((~finite).sum()),
        "excluded_finite_rows": len(complete) - len(retained),
        "retained_rows": len(retained),
    }, dataset_metadata


def equal_budget_tabrepo(scores: pd.DataFrame, random_trials: int) -> pd.DataFrame:
    """Use c1 and r1..rB, requiring every such candidate in retained families."""
    tags = ["c1", *[f"r{index}" for index in range(1, random_trials + 1)]]
    budget = scores.loc[scores["tag"].isin(tags)].copy()
    complete = budget.groupby(["dataset", "split", "family"], observed=True)["tag"].transform("nunique")
    budget = budget.loc[complete.eq(len(tags))]
    family_count = budget.groupby(["dataset", "split"], observed=True)["family"].transform("nunique")
    return budget.loc[family_count.ge(2), SCORE_COLUMNS]
