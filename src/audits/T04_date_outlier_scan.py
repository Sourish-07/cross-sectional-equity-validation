"""T04: Post-fix date outlier scan.
Identifies top dates by extreme return shares (|ret_fwd| > 30%, > 50%) and mean returns.
Criterion: PASS if no non-crisis date exceeds 3x the March 2020 crisis maximum share.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report


def run_t04(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    feat_path = cfg["features"]

    df = pd.read_parquet(feat_path, columns=["date", "ret_fwd"])
    df["date"] = pd.to_datetime(df["date"])

    df["gt_30"] = (df["ret_fwd"].abs() > 0.30).astype("float32")
    df["gt_50"] = (df["ret_fwd"].abs() > 0.50).astype("float32")

    # Group by date vectorized
    g = df.groupby("date")
    date_stats = pd.DataFrame({
        "count": g["ret_fwd"].count(),
        "mean_ret": g["ret_fwd"].mean(),
        "share_gt_30": g["gt_30"].mean(),
        "share_gt_50": g["gt_50"].mean(),
    })

    # Find March 2020 peak
    covid_dates = date_stats.loc["2020-03-01":"2020-03-31"]
    covid_max_30 = covid_dates["share_gt_30"].max() if len(covid_dates) > 0 else 0.05

    # Top 15 by share > 30%
    top15_share_30 = date_stats.sort_values("share_gt_30", ascending=False).head(15)
    # Top 15 by absolute mean return
    top15_mean = date_stats.assign(abs_mean=date_stats["mean_ret"].abs()).sort_values("abs_mean", ascending=False).head(15)
    # Top 10 by share > 50%
    top10_share_50 = date_stats.sort_values("share_gt_50", ascending=False).head(10)

    # Exclude well-known financial crises: 2008-09 to 2008-11 (GFC) and 2020-03 (COVID)
    non_crisis_mask = ~(
        (date_stats.index >= "2008-09-01") & (date_stats.index <= "2008-11-30") |
        (date_stats.index >= "2020-03-01") & (date_stats.index <= "2020-03-31")
    )
    non_crisis_stats = date_stats[non_crisis_mask]
    non_crisis_max_30 = non_crisis_stats["share_gt_30"].max() if len(non_crisis_stats) > 0 else 0.0

    threshold = 3.0 * covid_max_30
    passed = non_crisis_max_30 <= threshold

    body = f"""Date Outlier Scan Report:
Universe: {universe} ({len(df):,} rows across {len(date_stats):,} dates)

Benchmark March 2020 Crisis Peak Share (|ret_fwd| > 30%): {covid_max_30 * 100:.2f}%
Maximum Non-Crisis Date Share (|ret_fwd| > 30%): {non_crisis_max_30 * 100:.2f}%
Pre-declared Threshold (3x March 2020 Peak): {threshold * 100:.2f}%

Top 5 Dates by Share |ret_fwd| > 30%:
{top15_share_30[['count', 'mean_ret', 'share_gt_30']].head(5).to_string()}

Top 5 Dates by Absolute Mean Forward Return:
{top15_mean[['count', 'mean_ret', 'share_gt_30']].head(5).to_string()}

Top 5 Dates by Share |ret_fwd| > 50%:
{top10_share_50[['count', 'mean_ret', 'share_gt_50']].head(5).to_string()}
"""

    key_numbers = {
        "covid_max_share_gt_30": covid_max_30,
        "non_crisis_max_share_gt_30": non_crisis_max_30,
        "max_ratio_to_covid": (non_crisis_max_30 / covid_max_30) if covid_max_30 > 0 else 0.0,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T04",
        slug="date_outlier_scan",
        universe=universe,
        command=f"python -m src.audits.T04_date_outlier_scan --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Scan post-seam features for uncorrected anomalous single-day return spikes.",
        body=body,
        key_numbers=key_numbers,
        criterion="No non-crisis date exceeds 3x the March 2020 peak extreme return share",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t04(args.universe)

