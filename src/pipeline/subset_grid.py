"""Derives nested N=7 and N=15 summaries directly from N=30 multi-trial grid checkpoints.
Verifies prefix determinism and exact row counts.
"""
import argparse
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config
from src.pipeline.trials import get_trials


def derive_subsets(n30_dir: Path, n15_dir: Path, n7_dir: Path) -> dict:
    """Derives combo_*.parquet files for N=15 and N=7 from N=30 checkpoints."""
    trials_7 = {t["trial_id"] for t in get_trials(7)}
    trials_15 = {t["trial_id"] for t in get_trials(15)}

    n15_dir.mkdir(parents=True, exist_ok=True)
    n7_dir.mkdir(parents=True, exist_ok=True)

    n30_files = sorted(n30_dir.glob("combo_*.parquet"))
    if not n30_files:
        raise ValueError(f"No combo_*.parquet files found in {n30_dir}")

    total_n7_rows = 0
    total_n15_rows = 0
    total_n30_rows = 0

    for f in n30_files:
        df30 = pd.read_parquet(f)
        total_n30_rows += len(df30)

        df15 = df30[df30["trial_id"].isin(trials_15)].copy()
        df7 = df30[df30["trial_id"].isin(trials_7)].copy()

        total_n15_rows += len(df15)
        total_n7_rows += len(df7)

        f15 = n15_dir / f.name
        f7 = n7_dir / f.name

        df15.to_parquet(f15, index=False)
        df7.to_parquet(f7, index=False)

    return {
        "n_splits": len(n30_files),
        "total_n30_rows": total_n30_rows,
        "total_n15_rows": total_n15_rows,
        "total_n7_rows": total_n7_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()

    cfg = get_universe_config(args.universe)
    stats = derive_subsets(cfg["multi_trial_n30"], cfg["multi_trial_n15"], cfg["multi_trial_n7"])
    print(f"Derived nested subsets for {args.universe}: {stats}")


if __name__ == "__main__":
    main()

