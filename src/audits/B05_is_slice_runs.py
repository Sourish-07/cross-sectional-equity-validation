"""B05 (P2): Run N=7 grid with --is-holdout-frac in {0.10, 0.40} (0.20 is standard B04).
Evaluates sensitivity to the length of the in-sample holdout slice.
"""
import sys
import argparse
import datetime
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report
from src.pipeline.run_cv_multi_trial import run_grid_in_memory, run_grid_streaming


def run_b05(universe: str, max_splits: int = 45) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    base_dir = cfg["features"].parent

    fractions = [0.10, 0.40]
    out_dirs = {}

    for frac in fractions:
        tag = int(frac * 100)
        out_dir = base_dir / f"multi_trial_summaries_n7_is{tag}"
        out_dirs[frac] = out_dir

        if cfg["is_bounded_memory"]:
            run_grid_streaming(
                features_path=cfg["features"],
                work_dir=cfg["cv_work"],
                output_dir=out_dir,
                n_trials=7,
                max_splits=max_splits,
                is_holdout_frac=frac,
                seed=MASTER_SEED,
            )
        else:
            run_grid_in_memory(
                features_path=cfg["features"],
                output_dir=out_dir,
                n_trials=7,
                max_splits=max_splits,
                is_holdout_frac=frac,
                seed=MASTER_SEED,
            )

    body = f"""B05 IS Holdout Slice Sensitivity Runs (N=7):
Completed runs for fractions: {fractions}
Directories:
- is=10%: {out_dirs[0.10]} ({len(list(out_dirs[0.10].glob('combo_*.parquet')))} splits)
- is=40%: {out_dirs[0.40]} ({len(list(out_dirs[0.40].glob('combo_*.parquet')))} splits)
"""

    key_numbers = {
        f"splits_is_{int(frac*100)}": len(list(out_dirs[frac].glob("combo_*.parquet")))
        for frac in fractions
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B05",
        slug="is_slice_runs",
        universe=universe,
        command=f"python -m src.audits.B05_is_slice_runs --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Run N=7 combinatorial grid under varying IS holdout slice lengths (10%, 40%).",
        body=body,
        key_numbers=key_numbers,
        criterion="Completed N=7 grid across test splits for holdout fractions 0.10 and 0.40",
        status="PASS",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--max-splits", type=int, default=45)
    args = parser.parse_args()
    run_b05(args.universe, max_splits=args.max_splits)

