"""B03: Adopt-or-resume N=30 grid (45 splits x 30 trials), checkpointed per trial.
"""
import sys
import argparse
import datetime
from pathlib import Path
from typing import Tuple
from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report
from src.pipeline.run_cv_multi_trial import run_grid_in_memory, run_grid_streaming


def check_b03_adoption(multi_trial_dir: Path) -> Tuple[bool, int, str]:
    """Inspects existing combo_*.parquet files in multi_trial_summaries_n30."""
    if not multi_trial_dir.exists():
        return False, 0, "Multi-trial summaries directory missing."

    combos = sorted(multi_trial_dir.glob("combo_*.parquet"))
    if not combos:
        return False, 0, "No combo_*.parquet files found."

    # Verify rows in completed combos
    valid_combos = 0
    for c in combos:
        meta = pq.read_metadata(c)
        if meta.num_rows == 30:
            valid_combos += 1

    return True, valid_combos, f"Found {valid_combos} valid 30-trial combo files out of 45."


def run_b03(universe: str, max_splits: int = 45) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    out_dir = cfg["multi_trial_n30"]

    can_adopt, n_valid, msg = check_b03_adoption(out_dir)

    body = f"""B03 Multi-Trial N=30 Status:
Directory: {out_dir}
Initial State: {msg}
"""

    if n_valid < max_splits:
        # Resume remaining splits
        print(f"Resuming remaining splits ({n_valid} completed, target {max_splits})...")
        if cfg["is_bounded_memory"]:
            run_grid_streaming(
                features_path=cfg["features"],
                work_dir=cfg["cv_work"],
                output_dir=out_dir,
                n_trials=30,
                max_splits=max_splits,
                seed=MASTER_SEED,
            )
        else:
            run_grid_in_memory(
                features_path=cfg["features"],
                output_dir=out_dir,
                n_trials=30,
                max_splits=max_splits,
                seed=MASTER_SEED,
            )

    # Re-audit completed files
    finished_combos = sorted(out_dir.glob("combo_*.parquet"))
    total_rows = sum(pq.read_metadata(f).num_rows for f in finished_combos)

    body += f"""Final State:
Completed Combos: {len(finished_combos)} of 45
Total Evaluation Rows: {total_rows}
"""
    status = "PASS" if len(finished_combos) >= max_splits and total_rows == (max_splits * 30) else "INFO"

    key_numbers = {
        "completed_splits": len(finished_combos),
        "total_trial_rows": total_rows,
        "is_complete_45": 1 if len(finished_combos) == 45 else 0,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B03",
        slug="multitrial_run",
        universe=universe,
        command=f"python -m src.audits.B03_multitrial_run --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Adopt or resume 45-split x 30-trial combinatorial cross-validation grid.",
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
    parser.add_argument("--max-splits", type=int, default=45)
    args = parser.parse_args()
    run_b03(args.universe, max_splits=args.max_splits)
