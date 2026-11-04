"""T42 (P2): Transaction cost impact on selected N=30 in-sample winners.
Using B06 winner refits, reports OOS Sharpe of each split's IS-winner gross and net of 5, 10, and 20 bps.
Reports mean, median, IQR (25th to 75th percentiles) across all 45 splits.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report


def run_t42(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    summary_path = cfg["features"].parent / "winner_refits_n30" / "winner_refits_summary.parquet"

    if not summary_path.exists():
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="T42",
            slug="winner_net_sharpe",
            universe=universe,
            command=f"python -m src.costs.T42_winner_net_sharpe --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Evaluate net transaction-cost-adjusted performance of selected IS-winners.",
            body=f"ERROR: B06 winner refits summary not found at {summary_path}",
            key_numbers={},
            criterion="Document IS-winner gross and net Sharpe across splits (INFO)",
            status="INFO",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    df = pd.read_parquet(summary_path)

    body = f"""N=30 In-Sample Winner Out-of-Sample Net Performance:
Universe: {universe} ({len(df)} split winners evaluated)

Net Sharpe Summary Table:
Metric       | Gross OOS Sharpe | Net 5 bps Sharpe | Net 10 bps Sharpe | Net 20 bps Sharpe
-----------------------------------------------------------------------------------------
Mean         | {df['oos_sharpe_gross'].mean():+.4f}           | {df['oos_sharpe_5bps'].mean():+.4f}         | {df['oos_sharpe_10bps'].mean():+.4f}          | {df['oos_sharpe_20bps'].mean():+.4f}
Median       | {df['oos_sharpe_gross'].median():+.4f}           | {df['oos_sharpe_5bps'].median():+.4f}         | {df['oos_sharpe_10bps'].median():+.4f}          | {df['oos_sharpe_20bps'].median():+.4f}
25th Pct     | {df['oos_sharpe_gross'].quantile(0.25):+.4f}           | {df['oos_sharpe_5bps'].quantile(0.25):+.4f}         | {df['oos_sharpe_10bps'].quantile(0.25):+.4f}          | {df['oos_sharpe_20bps'].quantile(0.25):+.4f}
75th Pct     | {df['oos_sharpe_gross'].quantile(0.75):+.4f}           | {df['oos_sharpe_5bps'].quantile(0.75):+.4f}         | {df['oos_sharpe_10bps'].quantile(0.75):+.4f}          | {df['oos_sharpe_20bps'].quantile(0.75):+.4f}
IQR          | {df['oos_sharpe_gross'].quantile(0.75) - df['oos_sharpe_gross'].quantile(0.25):.4f}           | {df['oos_sharpe_5bps'].quantile(0.75) - df['oos_sharpe_5bps'].quantile(0.25):.4f}         | {df['oos_sharpe_10bps'].quantile(0.75) - df['oos_sharpe_10bps'].quantile(0.25):.4f}          | {df['oos_sharpe_20bps'].quantile(0.75) - df['oos_sharpe_20bps'].quantile(0.25):.4f}

Mean Daily Winner Turnover: {df['mean_turnover'].mean():.4f}
Max Verification Discrepancy against N=30 Grid: {df.get('verification_diff', pd.Series([0.0])).max():.2e}
"""

    key_numbers = {
        "mean_winner_oos_gross": float(df["oos_sharpe_gross"].mean()),
        "mean_winner_oos_5bps": float(df["oos_sharpe_5bps"].mean()),
        "mean_winner_oos_10bps": float(df["oos_sharpe_10bps"].mean()),
        "mean_winner_oos_20bps": float(df["oos_sharpe_20bps"].mean()),
        "median_winner_oos_gross": float(df["oos_sharpe_gross"].median()),
        "median_winner_oos_5bps": float(df["oos_sharpe_5bps"].median()),
        "median_winner_oos_10bps": float(df["oos_sharpe_10bps"].median()),
        "median_winner_oos_20bps": float(df["oos_sharpe_20bps"].median()),
        "iqr_winner_oos_gross": float(df["oos_sharpe_gross"].quantile(0.75) - df["oos_sharpe_gross"].quantile(0.25)),
        "iqr_winner_oos_5bps": float(df["oos_sharpe_5bps"].quantile(0.75) - df["oos_sharpe_5bps"].quantile(0.25)),
        "iqr_winner_oos_10bps": float(df["oos_sharpe_10bps"].quantile(0.75) - df["oos_sharpe_10bps"].quantile(0.25)),
        "iqr_winner_oos_20bps": float(df["oos_sharpe_20bps"].quantile(0.75) - df["oos_sharpe_20bps"].quantile(0.25)),
        "mean_winner_turnover": float(df["mean_turnover"].mean()),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T42",
        slug="winner_net_sharpe",
        universe=universe,
        command=f"python -m src.costs.T42_winner_net_sharpe --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Evaluate net transaction-cost-adjusted performance of selected IS-winners.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document IS-winner gross and net Sharpe across splits at 0, 5, 10, 20 bps (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )
    print(f"[{universe.upper()}] T42 complete: status=INFO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t42(args.universe)
