"""Configuration parameters and paths for the backtest-overfitting verification suite.
Master seed, universe definitions, seam specifications, and directories.
"""
from pathlib import Path
import pandas as pd

# Master Seed
MASTER_SEED = 20261101

# Seam and Calendar Specifications
SEAM_DATE = pd.Timestamp("2017-11-10")
SEAM_EXCLUSION_DAYS = 31  # 2017-11-10 plus the next 30 trading dates
EMBARGO_DAYS = 35         # 5 * 7 calendar days
TRADING_DAYS_PER_YEAR = 252
ANN_FACTOR = 252**0.5

# Portfolio Constraints
MAX_WEIGHT = 0.05
LIQUIDITY_MIN_PRICE = 1.0
LIQUIDITY_MIN_DOLLAR_VOL = 250_000.0
SANITY_MAX_ABS_RET = 0.75

# Feature Definitions
FEATURE_BASE_COLS = ["mom_5", "mr_5", "vol_20", "rel_volume"]
FEATURE_COLS = [f"{col}_{suffix}" for col in FEATURE_BASE_COLS for suffix in ("z", "rank")]

# Universe Definitions
ETF_MIN_TICKERS_PER_DAY = 100

REPO_ROOT = Path(".").resolve()

UNIVERSES = {
    "stellar": {
        "name": "stellar",
        "description": "Full universe (U.S. stocks + ETFs)",
        "raw_snapshot": Path("data/stellar/raw/master_stock_data_paper2_snapshot.csv"),
        "features": Path("data/stellar/processed/features.parquet"),
        "predictions": Path("data/stellar/processed/predictions.parquet"),
        "cv_work": Path("data/stellar/processed/cv_stream_work"),
        "multi_trial_n30": Path("data/stellar/processed/multi_trial_summaries_n30"),
        "multi_trial_n15": Path("data/stellar/processed/multi_trial_summaries_n15"),
        "multi_trial_n7": Path("data/stellar/processed/multi_trial_summaries_n7"),
        "output_dir": Path("Output/stellar"),
        "expected_features_rows": 19_580_947,
        "is_bounded_memory": True,
        "etf_trim": 0,
    },
    "etf": {
        "name": "etf",
        "description": "ETF-only subset (trimmed to >= 100 tickers/day)",
        "raw_snapshot": Path("data/etf/raw/master_stock_data_paper2_snapshot.csv"),
        "features": Path("data/etf/processed/features.parquet"),
        "predictions": Path("data/etf/processed/predictions.parquet"),
        "cv_work": Path("data/etf/processed/cv_stream_work"),
        "multi_trial_n30": Path("data/etf/processed/multi_trial_summaries_n30"),
        "multi_trial_n15": Path("data/etf/processed/multi_trial_summaries_n15"),
        "multi_trial_n7": Path("data/etf/processed/multi_trial_summaries_n7"),
        "output_dir": Path("Output/stellar_etf"),
        "expected_features_rows": 3_126_918,
        "is_bounded_memory": False,
        "etf_trim": ETF_MIN_TICKERS_PER_DAY,
    },
}

def get_universe_config(universe: str) -> dict:
    if universe not in UNIVERSES:
        raise ValueError(f"Unknown universe '{universe}'. Allowed: {list(UNIVERSES.keys())}")
    return UNIVERSES[universe]
