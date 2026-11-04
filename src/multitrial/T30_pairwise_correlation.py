"""T30: Mean pairwise correlation of configurations' OOS Sharpe across splits.
Quantifies shared cross-split covariance (macro factor loading) across N=7, 15, 30.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report


def run_t30(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    grid_sizes = [7, 15, 30]

    body = f"""Pairwise Correlation Analysis Across Splits (Shared Macro-Factor Exposure):
Universe: {universe}

Summary across Grid Sizes:
Size (N) | Configurations | Splits | Mean Pairwise Correlation | Median Correlation | IQR
"""
    key_numbers = {}

    for n in grid_sizes:
        grid_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        combos = sorted(grid_dir.glob("combo_*.parquet"))
        if not combos:
            continue

        frames = [pd.read_parquet(f) for f in combos]
        df_all = pd.concat(frames, ignore_index=True)

        # Pivot: rows = combo_id, columns = trial_id, values = oos_sharpe
        pivot = df_all.pivot(index="combo_id", columns="trial_id", values="oos_sharpe")
        corr_matrix = pivot.corr().values

        # Upper triangle without diagonal
        upper_idx = np.triu_indices(corr_matrix.shape[0], k=1)
        pairwise_corrs = corr_matrix[upper_idx]
        pairwise_corrs = pairwise_corrs[np.isfinite(pairwise_corrs)]

        mean_pw = float(np.mean(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        med_pw = float(np.median(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        q25 = float(np.percentile(pairwise_corrs, 25)) if len(pairwise_corrs) > 0 else np.nan
        q75 = float(np.percentile(pairwise_corrs, 75)) if len(pairwise_corrs) > 0 else np.nan

        body += (
            f"N={n:2d}     | {pivot.shape[1]:14d} | {pivot.shape[0]:6d} | "
            f"{mean_pw:.4f}                   | {med_pw:.4f}             | [{q25:.4f}, {q75:.4f}]\n"
        )

        key_numbers[f"mean_pairwise_corr_n{n}"] = mean_pw
        key_numbers[f"median_pairwise_corr_n{n}"] = med_pw
        key_numbers[f"pairwise_q25_n{n}"] = q25
        key_numbers[f"pairwise_q75_n{n}"] = q75

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T30",
        slug="pairwise_correlation",
        universe=universe,
        command=f"python -m src.multitrial.T30_pairwise_correlation --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Estimate mean pairwise cross-split correlation across model configurations.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document pairwise configuration correlation across grid sizes (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t30(args.universe)

