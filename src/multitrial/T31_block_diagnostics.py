"""T31: Block-level diagnostics and seam sensitivity for CPCV blocks.
Audits each of the 10 CPCV blocks:
- Date range and row count
- Mean PBO and within-split correlation across the 9 splits where the block is held out
- Mean winner OOS Sharpe
- Sensitivity: overall PBO excluding the block containing the November 2017 seam.
"""
import sys
import argparse
import datetime
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

from src.config import get_universe_config, SEAM_DATE
from src.reporting import save_report
from src.pipeline.cpcv_combinatorial import _row_balanced_blocks


def run_t31(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    feat_path = cfg["features"]
    n30_dir = cfg["multi_trial_n30"]

    df_feat = pd.read_parquet(feat_path, columns=["date"])
    dates = pd.to_datetime(df_feat["date"])
    blocks = _row_balanced_blocks(dates, n_blocks=10)

    combos = sorted(n30_dir.glob("combo_*.parquet"))
    if not combos:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="T31",
            slug="block_diagnostics",
            universe=universe,
            command=f"python -m src.multitrial.T31_block_diagnostics --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Diagnose per-block performance and evaluate sensitivity to the seam block.",
            body="ERROR: No N=30 combo files found.",
            key_numbers={},
            criterion="Document block-level PBO and seam block sensitivity (INFO)",
            status="INFO",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=feat_path,
        )
        return

    combo_pairs = list(combinations(range(10), 2))
    split_info = []

    for cid, f in enumerate(combos):
        df = pd.read_parquet(f)
        winner = df.sort_values("is_sharpe", ascending=False).iloc[0]
        med = df["oos_sharpe"].median()
        is_below = bool(winner["oos_sharpe"] < med)
        r_p = float(np.corrcoef(df["is_sharpe"], df["oos_sharpe"])[0, 1])

        b0, b1 = combo_pairs[cid]
        split_info.append({
            "cid": cid,
            "b0": b0,
            "b1": b1,
            "is_below": is_below,
            "rp": r_p,
            "winner_oos": float(winner["oos_sharpe"]),
        })

    df_splits = pd.DataFrame(split_info)

    block_rows = []
    seam_block_id = None

    for b in range(10):
        b_dates = blocks[b]
        d_min, d_max = pd.Timestamp(b_dates.min()), pd.Timestamp(b_dates.max())
        n_rows = dates.isin(b_dates).sum()

        if d_min <= SEAM_DATE <= d_max:
            seam_block_id = b

        # 9 splits where block b is in the test set (b0 == b or b1 == b)
        sub = df_splits[(df_splits["b0"] == b) | (df_splits["b1"] == b)]
        mean_pbo = float(sub["is_below"].mean()) if len(sub) > 0 else np.nan
        mean_r = float(sub["rp"].mean()) if len(sub) > 0 else np.nan
        mean_w_oos = float(sub["winner_oos"].mean()) if len(sub) > 0 else np.nan

        block_rows.append({
            "block_id": b,
            "start_date": str(d_min.date()),
            "end_date": str(d_max.date()),
            "rows": n_rows,
            "mean_pbo_9splits": mean_pbo,
            "mean_r_9splits": mean_r,
            "mean_winner_oos": mean_w_oos,
            "is_seam_block": (b == seam_block_id),
        })

    df_blocks = pd.DataFrame(block_rows)

    # Exclude seam block
    if seam_block_id is not None:
        sub_no_seam = df_splits[(df_splits["b0"] != seam_block_id) & (df_splits["b1"] != seam_block_id)]
        pbo_ex_seam = float(sub_no_seam["is_below"].mean()) if len(sub_no_seam) > 0 else np.nan
        r_ex_seam = float(sub_no_seam["rp"].mean()) if len(sub_no_seam) > 0 else np.nan
    else:
        pbo_ex_seam = float(df_splits["is_below"].mean())
        r_ex_seam = float(df_splits["rp"].mean())

    body = f"""CPCV Block-Level Performance & Seam Discontinuity Diagnostics:
Universe: {universe} (10 row-balanced blocks, C(10,2)=45 splits)

Block Table:
{df_blocks.to_string(index=False)}

Seam Block Sensitivity:
- Seam Date ({SEAM_DATE.date()}) Falls in Block: {seam_block_id}
- Overall Pooled PBO (All 45 Splits): {df_splits['is_below'].mean():.4f}
- Robust PBO Excluding Seam Block ({len(sub_no_seam)} splits): {pbo_ex_seam:.4f}
- Mean Pearson r Excluding Seam Block: {r_ex_seam:.4f}
"""

    key_numbers = {
        "seam_block_id": seam_block_id if seam_block_id is not None else -1,
        "overall_pbo": float(df_splits["is_below"].mean()),
        "pbo_excluding_seam_block": pbo_ex_seam,
        "mean_r_excluding_seam_block": r_ex_seam,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T31",
        slug="block_diagnostics",
        universe=universe,
        command=f"python -m src.multitrial.T31_block_diagnostics --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Quantify per-block PBO and examine sensitivity to the November 2017 seam block.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document per-block metrics and seam exclusion sensitivity (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t31(args.universe)

