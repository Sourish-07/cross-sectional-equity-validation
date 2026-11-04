"""T05: Universe descriptive statistics and cross-sectional coverage.
Reports rows, unique tickers, dates, daily cross-section distribution, filter drop rates,
and comparison between date-balanced vs row-balanced fold and block sizes.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, EMBARGO_DAYS
from src.reporting import save_report
from src.pipeline.validation import get_cpcv_splits
from src.pipeline.cpcv_combinatorial import _row_balanced_blocks


def run_t05(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    feat_path = cfg["features"]
    raw_path = cfg["raw_snapshot"]

    df = pd.read_parquet(feat_path, columns=["date", "ticker"])
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype("category")

    n_rows = len(df)
    n_tickers = df["ticker"].nunique()
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    n_dates = len(dates)

    names_per_date = df.groupby("date")["ticker"].count()
    min_names = int(names_per_date.min())
    med_names = float(names_per_date.median())
    max_names = int(names_per_date.max())

    # Raw snapshot comparison
    raw_rows = 0
    raw_tickers = set()
    for chunk in pd.read_csv(raw_path, usecols=["date", "ticker"], chunksize=1_000_000):
        raw_rows += len(chunk)
        raw_tickers.update(chunk["ticker"].unique())
    drop_pct = float(1.0 - (n_rows / raw_rows))

    # K=20 Row-Balanced vs Date-Balanced
    # Date-balanced
    k = 20
    date_blocks = np.array_split(dates, k)
    date_bal_sizes = [df["date"].isin(b).sum() for b in date_blocks]
    date_bal_ratio = max(date_bal_sizes) / (min(date_bal_sizes) + 1e-9)

    # Row-balanced
    row_splits = list(get_cpcv_splits(df["date"], n_splits=k, embargo_days=EMBARGO_DAYS))
    row_bal_sizes = [len(te) for _, te in row_splits]
    row_bal_ratio = max(row_bal_sizes) / (min(row_bal_sizes) + 1e-9)

    body = f"""Universe Summary & Sample Composition Statistics:
Universe: {universe}
Total Rows: {n_rows:,} (retained from {raw_rows:,} raw rows; drop rate {drop_pct * 100:.1f}%)
Unique Tickers: {n_tickers:,} (from {len(raw_tickers):,} raw tickers)
Trading Dates: {n_dates:,} ({dates[0].date()} to {dates[-1].date()})

Daily Active Cross-Section (names per date):
Min: {min_names:,} | 25%: {names_per_date.quantile(0.25):.0f} | Median: {med_names:.0f} | 75%: {names_per_date.quantile(0.75):.0f} | Max: {max_names:,}

Fold Balance Comparison (K=20 folds):
- Date-Balanced Folds: Min={min(date_bal_sizes):,}, Max={max(date_bal_sizes):,}, Max/Min Ratio={date_bal_ratio:.2f}
- Row-Balanced Folds:  Min={min(row_bal_sizes):,}, Max={max(row_bal_sizes):,}, Max/Min Ratio={row_bal_ratio:.2f}
"""

    key_numbers = {
        "n_rows": n_rows,
        "n_tickers": n_tickers,
        "n_dates": n_dates,
        "median_names_per_day": med_names,
        "filter_drop_pct": drop_pct,
        "date_balanced_ratio": date_bal_ratio,
        "row_balanced_ratio": row_bal_ratio,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T05",
        slug="universe_stats",
        universe=universe,
        command=f"python -m src.audits.T05_universe_stats --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Report universe demographics, filter drops, and row-balanced fold properties.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document universe metrics and confirm row-balanced ratio < date-balanced ratio (INFO)",
        status="INFO",
        raw_snapshot_path=raw_path,
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t05(args.universe)

