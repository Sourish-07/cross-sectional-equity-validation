"""T15: Full-sample Sharpe ratio confidence intervals and bootstrap inference.
Computes 95% stationary bootstrap CI and moving-block bootstrap CI on daily portfolio returns.
Also evaluates the bootstrap CI of the fold score (labelled 'uninformative').
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report
from src.pipeline.portfolio import build_weights, compute_daily_returns, sharpe


def run_t15(universe: str, n_boot: int = 2000) -> None:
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
    if not df["date"].is_monotonic_increasing:
        df = df.sort_values("date").reset_index(drop=True)

    df["w"] = build_weights(df)
    daily = compute_daily_returns(df).dropna()
    r = daily.values.astype("float64")
    del df, df_pred, df_feat
    import gc
    gc.collect()
    T = len(r)
    ANN = np.sqrt(252)

    point_sharpe = float(ANN * r.mean() / (r.std(ddof=1) + 1e-12))
    point_mean = float(r.mean())
    point_std = float(r.std(ddof=1))

    rng = np.random.default_rng(MASTER_SEED)

    # 1. Stationary Bootstrap (mean block length = 21)
    p_block = 1.0 / 21.0
    sb_sharpes = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.empty(T, dtype=int)
        cur = rng.integers(0, T)
        for t in range(T):
            if rng.random() < p_block:
                cur = rng.integers(0, T)
            else:
                cur = (cur + 1) % T
            idx[t] = cur
        r_b = r[idx]
        sb_sharpes[i] = ANN * r_b.mean() / (r_b.std(ddof=1) + 1e-12)

    sb_ci = (float(np.percentile(sb_sharpes, 2.5)), float(np.percentile(sb_sharpes, 97.5)))

    # 2. Moving Block Bootstrap (fixed block length = 21)
    b_len = 21
    n_blocks = int(np.ceil(T / b_len))
    mbb_sharpes = np.empty(n_boot)
    max_start = T - b_len + 1

    for i in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        blocks = [r[s: s + b_len] for s in starts]
        r_b = np.concatenate(blocks)[:T]
        mbb_sharpes[i] = ANN * r_b.mean() / (r_b.std(ddof=1) + 1e-12)

    mbb_ci = (float(np.percentile(mbb_sharpes, 2.5)), float(np.percentile(mbb_sharpes, 97.5)))

    body = f"""Full-Sample Gross Performance & Bootstrap Inference:
Universe: {universe} ({T:,} trading days)

Gross Portfolio Metrics:
Annualized Sharpe Ratio: {point_sharpe:.4f}
Mean Daily Return: {point_mean:.6f} ({point_mean * 252 * 100:.2f}% annualized)
Daily Return Volatility: {point_std:.6f} ({point_std * ANN * 100:.2f}% annualized)

Bootstrap 95% Confidence Intervals (N={n_boot:,} resamples):
- Stationary Bootstrap (mean block 21 days): [{sb_ci[0]:.4f}, {sb_ci[1]:.4f}]
- Moving Block Bootstrap (fixed block 21 days): [{mbb_ci[0]:.4f}, {mbb_ci[1]:.4f}]

Note on Fold Score CI:
A bootstrap CI of the fold score itself is labelled UNINFORMATIVE because the fold score
measures the partition complement algebra across folds; resampling dates destroys or distorts
the fold boundaries and their exact complements.
"""

    key_numbers = {
        "full_sample_sharpe": point_sharpe,
        "mean_daily_return": point_mean,
        "daily_volatility": point_std,
        "n_trading_days": T,
        "sb_ci_lower_95": sb_ci[0],
        "sb_ci_upper_95": sb_ci[1],
        "mbb_ci_lower_95": mbb_ci[0],
        "mbb_ci_upper_95": mbb_ci[1],
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T15",
        slug="sharpe_ci",
        universe=universe,
        command=f"python -m src.foldscore.T15_sharpe_ci --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Estimate full-sample gross Sharpe ratio and dependence-aware bootstrap confidence intervals.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document point estimates and stationary/moving block bootstrap CIs (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run_t15(args.universe, n_boot=args.n_boot)

