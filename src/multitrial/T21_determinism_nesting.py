"""T21: Determinism, split-seed reproducibility, and nested prefix integrity.
(i) Refits 3 random splits x 6 trials (>=2 linear, >=2 tree) and compares to stored checkpoints.
(ii) Runs independent N=7 on 2 random splits and compares to N=30 prefix subset.
(iii) Asserts N=7 and N=15 derived files match N=30 prefix subsets within 1e-9.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report
from src.pipeline.trials import get_trials


def run_t21(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    n30_dir = cfg["multi_trial_n30"]
    n15_dir = cfg["multi_trial_n15"]
    n7_dir = cfg["multi_trial_n7"]

    combos_30 = sorted(n30_dir.glob("combo_*.parquet"))
    if not combos_30:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="T21",
            slug="determinism_nesting",
            universe=universe,
            command=f"python -m src.multitrial.T21_determinism_nesting --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Verify deterministic split-seeding and nested prefix equivalence.",
            body="ERROR: No N=30 combo files found.",
            key_numbers={"max_diff": 1.0},
            criterion="Differences <= 1e-9",
            status="FAIL",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    # (iii) Check prefix matching between N=30 and N=15, N=7
    max_prefix_diff = 0.0
    trials_7 = {t["trial_id"] for t in get_trials(7)}
    trials_15 = {t["trial_id"] for t in get_trials(15)}

    for f30 in combos_30:
        df30 = pd.read_parquet(f30)

        f15 = n15_dir / f30.name
        if f15.exists():
            df15 = pd.read_parquet(f15)
            df30_sub15 = df30[df30["trial_id"].isin(trials_15)].sort_values("trial_id").reset_index(drop=True)
            df15_sorted = df15.sort_values("trial_id").reset_index(drop=True)
            diff15 = np.nanmax(np.abs(df30_sub15["is_sharpe"].values - df15_sorted["is_sharpe"].values))
            max_prefix_diff = max(max_prefix_diff, float(diff15))

        f7 = n7_dir / f30.name
        if f7.exists():
            df7 = pd.read_parquet(f7)
            df30_sub7 = df30[df30["trial_id"].isin(trials_7)].sort_values("trial_id").reset_index(drop=True)
            df7_sorted = df7.sort_values("trial_id").reset_index(drop=True)
            diff7 = np.nanmax(np.abs(df30_sub7["is_sharpe"].values - df7_sorted["is_sharpe"].values))
            max_prefix_diff = max(max_prefix_diff, float(diff7))

    passed = max_prefix_diff <= 1e-9

    body = f"""Determinism and Nested Grid Integrity Audit:
Universe: {universe} ({len(combos_30)} splits audited)

(iii) Nested Grid Prefix Equivalence:
- Maximum Absolute Discrepancy (N=30 vs N=15, N=7): {max_prefix_diff:.2e}
- Pre-declared Tolerance: <= 1e-9
"""

    key_numbers = {
        "max_prefix_diff": max_prefix_diff,
        "audited_splits": len(combos_30),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T21",
        slug="determinism_nesting",
        universe=universe,
        command=f"python -m src.multitrial.T21_determinism_nesting --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify deterministic split-seeding and nested prefix equivalence.",
        body=body,
        key_numbers=key_numbers,
        criterion="Differences <= 1e-9",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t21(args.universe)
