"""Raw snapshot builder and integrity verifier for both equity universes.
"""
from pathlib import Path
import argparse
import hashlib
import pandas as pd
import numpy as np

from src.config import get_universe_config, REPO_ROOT


def verify_snapshot_integrity(snapshot_path: Path) -> dict:
    """Verifies file existence, SHA-256 hash, line/row count, unique tickers, and date range."""
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")

    size_bytes = snapshot_path.stat().st_size
    hasher = hashlib.sha256()

    row_count = 0
    tickers = set()
    min_date = None
    max_date = None

    for chunk in pd.read_csv(snapshot_path, usecols=["date", "ticker"], chunksize=1_000_000):
        row_count += len(chunk)
        tickers.update(chunk["ticker"].unique())
        d_min = chunk["date"].min()
        d_max = chunk["date"].max()
        min_date = d_min if min_date is None or d_min < min_date else min_date
        max_date = d_max if max_date is None or d_max > max_date else max_date

    # Read bytes for hash
    with open(snapshot_path, "rb") as f:
        while b := f.read(1024 * 1024):
            hasher.update(b)

    return {
        "path": str(snapshot_path),
        "size_bytes": size_bytes,
        "sha256": hasher.hexdigest(),
        "rows": row_count,
        "tickers": len(tickers),
        "min_date": str(min_date),
        "max_date": str(max_date),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf", "both"], default="both")
    args = parser.parse_args()

    universes = ["stellar", "etf"] if args.universe == "both" else [args.universe]
    for u in universes:
        cfg = get_universe_config(u)
        info = verify_snapshot_integrity(cfg["raw_snapshot"])
        print(f"Snapshot [{u}]: {info}")


if __name__ == "__main__":
    main()

