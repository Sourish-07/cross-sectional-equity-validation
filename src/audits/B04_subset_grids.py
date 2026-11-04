"""B04: Derive N=7 and N=15 from N=30 via subset_grid.py; assert exact row/trial counts.
"""
import sys
import argparse
import datetime
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config
from src.reporting import save_report
from src.pipeline.subset_grid import derive_subsets


def run_b04(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)

    n30_dir = cfg["multi_trial_n30"]
    n15_dir = cfg["multi_trial_n15"]
    n7_dir = cfg["multi_trial_n7"]

    combos_30 = list(n30_dir.glob("combo_*.parquet"))
    n_splits = len(combos_30)

    if n_splits == 0:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="B04",
            slug="subset_grids",
            universe=universe,
            command=f"python -m src.audits.B04_subset_grids --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Derive nested N=7 and N=15 sub-grids from completed N=30 runs.",
            body=f"ERROR: No N=30 combo files found in {n30_dir}",
            key_numbers={"n_splits": 0},
            criterion="Derived N=7 and N=15 exist with exact prefix rows",
            status="FAIL",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    stats = derive_subsets(n30_dir, n15_dir, n7_dir)

    body = f"""B04 Nested Subset Grids Derived:
Source N=30 Directory: {n30_dir} ({stats['n_splits']} splits, {stats['total_n30_rows']:,} rows)
Target N=15 Directory: {n15_dir} ({stats['n_splits']} splits, {stats['total_n15_rows']:,} rows)
Target N=7  Directory: {n7_dir}  ({stats['n_splits']} splits, {stats['total_n7_rows']:,} rows)

Row count checks:
- N=15 rows / split: {stats['total_n15_rows'] / stats['n_splits']} (expected 15.0)
- N=7  rows / split: {stats['total_n7_rows'] / stats['n_splits']} (expected 7.0)
"""

    expected_n15 = stats["n_splits"] * 15
    expected_n7 = stats["n_splits"] * 7
    passed = (stats["total_n15_rows"] == expected_n15) and (stats["total_n7_rows"] == expected_n7)

    key_numbers = {
        "n_splits": stats["n_splits"],
        "n30_rows": stats["total_n30_rows"],
        "n15_rows": stats["total_n15_rows"],
        "n7_rows": stats["total_n7_rows"],
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B04",
        slug="subset_grids",
        universe=universe,
        command=f"python -m src.audits.B04_subset_grids --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Derive nested N=7 and N=15 sub-grids from completed N=30 runs.",
        body=body,
        key_numbers=key_numbers,
        criterion="Exact match: total rows equal n_splits * 15 and n_splits * 7",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_b04(args.universe)

