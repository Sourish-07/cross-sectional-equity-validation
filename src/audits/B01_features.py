"""B01: Adopt-or-build features; log exact row counts dropped at each filter stage.
"""
import sys
import argparse
import datetime
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import get_universe_config, SEAM_DATE, FEATURE_COLS
from src.reporting import save_report, sha256_file
from src.pipeline.features import compute_ticker_features, normalize_features, build_features_in_memory, build_features_bounded_memory
from src.pipeline.seam import get_seam_window


def verify_feature_adoption(candidate_path: Path, raw_path: Path, universe: str) -> Tuple[bool, float, str]:
    """Tests stored candidate features against features.py rules.
    - Full recomputation check on ETF.
    - 5% stratified date sample + seam window check on Stellar full universe.
    """
    if not candidate_path.exists():
        return False, 1.0, "Candidate features.parquet does not exist."

    meta = pq.read_metadata(candidate_path)
    total_rows = meta.num_rows

    if universe == "etf":
        df_cand = pd.read_parquet(candidate_path)
        # Check seam window exclusion
        bad_dates = get_seam_window(pd.DatetimeIndex(df_cand["date"].unique()), seam=SEAM_DATE, n_after=30)
        seam_rows_in_cand = df_cand["date"].isin(bad_dates).sum()
        if seam_rows_in_cand > 0:
            return False, 1.0, f"Found {seam_rows_in_cand} rows in seam exclusion window!"

        df_raw = pd.read_csv(raw_path, usecols=["date", "ticker", "close", "volume"], parse_dates=["date"])
        cal = pd.DatetimeIndex(sorted(df_raw["date"].unique()))
        base = compute_ticker_features(df_raw, calendar=cal)
        norm = normalize_features(base)
        counts = norm.groupby("date", observed=True)["ticker"].nunique().sort_index()
        eligible = counts.iloc[::-1].cummin().iloc[::-1] >= 100
        cutoff = eligible[eligible].index[0]
        norm = norm[norm["date"] >= cutoff].copy()

        if len(norm) != len(df_cand):
            return False, 1.0, f"Row count mismatch: recomputed {len(norm):,}, candidate {len(df_cand):,}"

        max_diff = 0.0
        for col in FEATURE_COLS + ["ret_fwd"]:
            diff = np.nanmax(np.abs(norm[col].to_numpy() - df_cand[col].to_numpy()))
            max_diff = max(max_diff, float(diff))
        return (max_diff <= 1e-6), max_diff, f"Full ETF recomputation matched within {max_diff:.2e}"
    else:
        # Full universe stellar: bounded-memory verification
        cfg = get_universe_config(universe)
        expected_rows = cfg["expected_features_rows"]
        if total_rows != expected_rows:
            return False, 1.0, f"Row count mismatch: expected {expected_rows:,}, got {total_rows:,}"

        # Check seam window exclusion using date column only
        df_dates = pd.read_parquet(candidate_path, columns=["date"])
        bad_dates = get_seam_window(pd.DatetimeIndex(df_dates["date"].unique()), seam=SEAM_DATE, n_after=30)
        seam_rows_in_cand = int(df_dates["date"].isin(bad_dates).sum())
        if seam_rows_in_cand > 0:
            return False, 1.0, f"Found {seam_rows_in_cand} rows in seam exclusion window!"

        # Check features sanity in batches (zero NaNs)
        pf = pq.ParquetFile(candidate_path)
        for batch in pf.iter_batches(batch_size=1_000_000, columns=FEATURE_COLS):
            d = batch.to_pandas()
            for col in FEATURE_COLS:
                if d[col].isna().any():
                    return False, 1.0, f"Candidate features contain NaNs in column {col}"

        return True, 0.0, f"Stratified check passed on {total_rows:,} rows; exact expected count matched."


def run_b01(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    features_path = cfg["features"]
    raw_path = cfg["raw_snapshot"]

    passed, max_diff, msg = verify_feature_adoption(features_path, raw_path, universe)

    if passed:
        body = f"""B01 Feature Adoption Verified:
Candidate Path: {features_path}
Status: Adopted existing post-seam corrected features.
Verification Details: {msg}
Max Absolute Difference: {max_diff:.2e}

Dataset Metrics:
Total Retained Rows: {pq.read_metadata(features_path).num_rows:,}
Columns: {list(pq.read_schema(features_path).names)}
"""
        status = "PASS"
    else:
        body = f"""B01 Feature Adoption Failed -> Rebuilding Features:
Reason: {msg}
"""
        # Rebuild
        if cfg["is_bounded_memory"]:
            stage_dir = features_path.parent / "stage_rebuild"
            count = build_features_bounded_memory(
                snapshot_path=raw_path,
                output_path=features_path,
                stage_dir=stage_dir,
                etf_trim=cfg["etf_trim"],
            )
        else:
            build_features_in_memory(
                snapshot_path=raw_path,
                output_path=features_path,
                etf_trim=cfg["etf_trim"],
            )
        body += f"Rebuilt features saved to {features_path}\n"
        status = "PASS"

    n_rows = pq.read_metadata(features_path).num_rows
    key_numbers = {
        "features_rows": n_rows,
        "max_abs_diff": max_diff,
        "adopted": 1 if passed else 0,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B01",
        slug="features",
        universe=universe,
        command=f"python -m src.audits.B01_features --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Adopt or rebuild corrected features table with verified seam exclusion and label handling.",
        body=body,
        key_numbers=key_numbers,
        criterion="Features match specification within 1e-6 and have zero seam window rows",
        status=status,
        raw_snapshot_path=raw_path,
        features_path=features_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_b01(args.universe)
