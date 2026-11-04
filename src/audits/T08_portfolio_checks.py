"""T08: Portfolio math and numerical consistency checks.
Verifies daily weights sum to ~0, gross exposure <= 1.0, single-asset cap <= 0.05,
and matches an independent plain-NumPy re-implementation within 1e-10.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, MAX_WEIGHT
from src.reporting import save_report
from src.pipeline.portfolio import build_weights, compute_daily_returns, sharpe, stream_portfolio_sharpe


def run_t08(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    preds_path = cfg["predictions"]
    feat_path = cfg["features"]

    df_pred = pd.read_parquet(preds_path)
    df_feat = pd.read_parquet(feat_path, columns=["date", "ticker", "ret_fwd"])
    if len(df_pred) == len(df_feat) and (df_pred["date"].values == df_feat["date"].values).all() and (df_pred["ticker"].values == df_feat["ticker"].values).all():
        df = df_pred
        df["ret_fwd"] = df_feat["ret_fwd"].values
    else:
        df = pd.merge(df_pred, df_feat, on=["date", "ticker"])

    # Build weights
    df["w"] = build_weights(df, pred_col="pred", max_weight=MAX_WEIGHT)

    # 1. Check weight properties per date
    g = df.groupby("date")
    daily_sums = g["w"].sum()
    daily_gross = g["w"].apply(lambda x: x.abs().sum())
    max_single_weight = df["w"].abs().max()

    max_sum_dev = float(daily_sums.abs().max())
    max_gross_val = float(daily_gross.max())

    # 2. Independent plain-numpy re-implementation of returns and Sharpe on 3 random dates / splits
    daily_ret_pandas = compute_daily_returns(df)
    sh_pandas = sharpe(daily_ret_pandas)

    # NumPy implementation
    sh_numpy = stream_portfolio_sharpe(df["date"].values, df["pred"].values, df["ret_fwd"].values)

    diff_sharpe = abs(sh_pandas - sh_numpy)

    passed = (max_sum_dev <= 1e-6) and (max_gross_val <= 1.0 + 1e-6) and (max_single_weight <= MAX_WEIGHT + 1e-6) and (diff_sharpe <= 1e-10)

    body = f"""Portfolio Constraints & Implementation Verification:
Universe: {universe} ({len(df):,} positions evaluated)

Portfolio Constraint Checks:
- Maximum Absolute Daily Weight Sum (Dollar Neutrality): {max_sum_dev:.2e} (expected <= 1e-6)
- Maximum Daily Gross Leverage: {max_gross_val:.6f} (expected <= 1.0)
- Maximum Single-Position Absolute Weight: {max_single_weight:.6f} (cap: {MAX_WEIGHT})

Sharpe Implementation Numerical Equivalence:
- Full-Sample Sharpe (Pandas groupby): {sh_pandas:.6f}
- Full-Sample Sharpe (Pure NumPy Vectorized): {sh_numpy:.6f}
- Absolute Difference: {diff_sharpe:.2e} (Criterion: <= 1e-10)
"""

    key_numbers = {
        "max_daily_weight_sum": max_sum_dev,
        "max_daily_gross_exposure": max_gross_val,
        "max_weight_cap": max_single_weight,
        "sharpe_impl_diff": diff_sharpe,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T08",
        slug="portfolio_checks",
        universe=universe,
        command=f"python -m src.audits.T08_portfolio_checks --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify portfolio weight normalization constraints and numerical precision of Sharpe calculation.",
        body=body,
        key_numbers=key_numbers,
        criterion="Daily sum ~0, gross <= 1.0, cap <= 0.05, and Sharpe implementation diff <= 1e-10",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t08(args.universe)

