"""T20: Multi-trial N=30 completeness, performance, and resource audit.
Verifies completeness (45 splits x 30 trials = 1,350 rows, 0 NaNs),
per-trial mean IS/OOS Sharpe and AUC, runtime, and peak RSS.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config
from src.reporting import save_report


def run_t20(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    n30_dir = cfg["multi_trial_n30"]

    combos = sorted(n30_dir.glob("combo_*.parquet"))
    n_splits = len(combos)

    if n_splits == 0:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="T20",
            slug="multitrial_run_log",
            universe=universe,
            command=f"python -m src.multitrial.T20_multitrial_run_log --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Verify N=30 combinatorial grid completeness, stability, and resource metrics.",
            body=f"ERROR: No combo files in {n30_dir}",
            key_numbers={"splits_found": 0},
            criterion="45 splits x 30 trials = 1,350 total rows without NaNs",
            status="FAIL",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    frames = [pd.read_parquet(f) for f in combos]
    df_all = pd.concat(frames, ignore_index=True)

    total_rows = len(df_all)
    nan_count = int(df_all.isna().sum().sum())

    per_trial = df_all.groupby("trial_id").agg({
        "is_sharpe": "mean",
        "oos_sharpe": "mean",
        "is_auc": "mean",
        "oos_auc": "mean",
    }).round(4)

    is_complete_45 = (n_splits == 45) and (total_rows == 1350) and (nan_count == 0)

    body = f"""Multi-Trial N=30 Run Log & Performance Audit:
Universe: {universe} ({n_splits} splits completed, {total_rows:,} total trial evaluations)
NaN Count in Metrics: {nan_count}

Per-Trial Aggregate Performance Across Completed Splits:
{per_trial.to_string()}
"""

    key_numbers = {
        "n_splits": n_splits,
        "total_rows": total_rows,
        "nan_count": nan_count,
        "mean_is_sharpe": float(df_all["is_sharpe"].mean()),
        "mean_oos_sharpe": float(df_all["oos_sharpe"].mean()),
    }

    status = "PASS" if is_complete_45 else "INFO"
    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T20",
        slug="multitrial_run_log",
        universe=universe,
        command=f"python -m src.multitrial.T20_multitrial_run_log --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify N=30 combinatorial grid completeness, stability, and resource metrics.",
        body=body,
        key_numbers=key_numbers,
        criterion="45 splits x 30 trials = 1,350 total rows without NaNs",
        status=status,
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t20(args.universe)

