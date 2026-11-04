"""B00: Verify raw inputs (file existence, SHA-256 hashes, sizes, row/ticker/date counts).
"""
import sys
import argparse
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import get_universe_config
from src.reporting import save_report, sha256_file


def run_b00(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    raw_path = cfg["raw_snapshot"]

    if not raw_path.exists():
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="B00",
            slug="verify_inputs",
            universe=universe,
            command=f"python -m src.audits.B00_verify_inputs --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Verify existence and structural integrity of raw equity snapshot input.",
            body=f"ERROR: Raw snapshot file {raw_path} not found.",
            key_numbers={"file_exists": 0},
            criterion="Raw snapshot exists and is non-empty",
            status="FAIL",
            raw_snapshot_path=raw_path,
        )
        return

    size_mb = raw_path.stat().st_size / (1024 * 1024)
    file_sha = sha256_file(raw_path)

    # Read calendar and tickers in chunks
    row_count = 0
    unique_tickers = set()
    dates_list = []

    for chunk in pd.read_csv(raw_path, usecols=["date", "ticker"], chunksize=1_000_000):
        row_count += len(chunk)
        unique_tickers.update(chunk["ticker"].unique())
        dates_list.append(chunk["date"].min())
        dates_list.append(chunk["date"].max())

    min_date = min(dates_list)
    max_date = max(dates_list)

    body = f"""Raw Snapshot Verification Report:
Path: {raw_path}
File Size: {size_mb:.2f} MB ({raw_path.stat().st_size:,} bytes)
SHA-256: {file_sha}
Total Rows: {row_count:,}
Unique Tickers: {len(unique_tickers):,}
Date Range: {min_date} to {max_date}
"""

    key_numbers = {
        "size_mb": size_mb,
        "row_count": row_count,
        "unique_tickers": len(unique_tickers),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B00",
        slug="verify_inputs",
        universe=universe,
        command=f"python -m src.audits.B00_verify_inputs --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify existence and structural integrity of raw equity snapshot input.",
        body=body,
        key_numbers=key_numbers,
        criterion="Raw snapshot exists, rows > 1M, tickers > 100",
        status="PASS" if row_count > 1_000_000 and len(unique_tickers) > 100 else "FAIL",
        raw_snapshot_path=raw_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_b00(args.universe)

