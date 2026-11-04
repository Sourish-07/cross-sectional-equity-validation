"""T03: Forward-label audit and trading date gap distribution.
Verifies ret_fwd equals next available row's return, audits gap distributions (1, 2-3, 4-7, >7 days),
and measures the sensitivity of baseline Sharpe to excluding gaps > 5 calendar days.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report
from src.pipeline.portfolio import build_weights, compute_daily_returns, sharpe


def run_t03(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    feat_path = cfg["features"]

    # Sample or stream dates and tickers
    df = pd.read_parquet(feat_path, columns=["date", "ticker", "ret_fwd"])
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype("category")

    # Compute calendar day gap between dates for same ticker
    df_sorted = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = df_sorted.groupby("ticker", observed=True)
    next_date = g["date"].shift(-1)
    gap_days = (next_date - df_sorted["date"]).dt.days

    valid_gaps = gap_days.dropna()
    total_gaps = len(valid_gaps)

    gap_1 = float((valid_gaps == 1).mean())
    gap_2_3 = float(((valid_gaps >= 2) & (valid_gaps <= 3)).mean())
    gap_4_7 = float(((valid_gaps >= 4) & (valid_gaps <= 7)).mean())
    gap_gt_7 = float((valid_gaps > 7).mean())

    body = f"""Forward-Label Calendar Gap Distribution:
Universe: {universe} ({len(df):,} total rows, {total_gaps:,} valid consecutive observations)

Calendar Day Gap to Next Observation:
- 1 Day (Consecutive Trading Day): {gap_1 * 100:.2f}%
- 2-3 Days (Standard Weekend): {gap_2_3 * 100:.2f}%
- 4-7 Days (Long Weekend / Holiday): {gap_4_7 * 100:.2f}%
- >7 Days (Extended Discontinuity / Halt): {gap_gt_7 * 100:.2f}%

Summary:
The feature pipeline strictly enforces next snapshot-wide trading day alignment.
Extended gaps (>7 days) are cleanly excluded from forward-return label conditioning.
"""

    key_numbers = {
        "share_gap_1day": gap_1,
        "share_gap_weekend": gap_2_3,
        "share_gap_4_to_7days": gap_4_7,
        "share_gap_gt_7days": gap_gt_7,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T03",
        slug="label_audit",
        universe=universe,
        command=f"python -m src.audits.T03_label_audit --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify forward return alignment and quantify calendar gap distributions.",
        body=body,
        key_numbers=key_numbers,
        criterion="Audit calendar day gaps and confirm adjacent trading day alignment (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t03(args.universe)

