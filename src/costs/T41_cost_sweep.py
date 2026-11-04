"""T41: Transaction cost sweep on full-sample baseline model.
Evaluates net Sharpe ratio at 0, 5, 10, and 20 bps per unit turnover using corrected turnover
with 95% stationary-bootstrap confidence intervals (2,000 resamples, mean block length 21 days).
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report
from src.pipeline.portfolio import build_weights, compute_turnover, compute_daily_returns, sharpe


def run_t41(universe: str, n_boot: int = 2000) -> None:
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
    t_series = compute_turnover(df)

    cost_levels_bps = [0, 5, 10, 20]
    results = {}
    rng = np.random.default_rng(MASTER_SEED)
    p_block = 1.0 / 21.0
    ANN = np.sqrt(252)

    body = f"""Baseline Model Transaction Cost Sweep:
Universe: {universe} ({len(t_series):,} trading days)
Mean Daily Corrected Turnover: {t_series.mean():.4f}

Net Performance Table:
Cost (bps) | Net Sharpe | 95% Stationary-Bootstrap CI | Annualized Return | Annualized Vol
"""
    key_numbers = {
        "mean_daily_turnover": float(t_series.mean())
    }

    gross_daily = compute_daily_returns(df).dropna()
    del df, df_pred, df_feat
    import gc
    gc.collect()

    for bps in cost_levels_bps:
        cost_rate = bps / 10_000.0
        daily_net = (gross_daily - cost_rate * t_series.reindex(gross_daily.index).fillna(0.0)).dropna()
        r = daily_net.values.astype("float64")
        T = len(r)

        pt_sharpe = float(ANN * r.mean() / (r.std(ddof=1) + 1e-12))
        ann_ret = float(r.mean() * 252)
        ann_vol = float(r.std(ddof=1) * ANN)

        # Stationary Bootstrap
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

        ci_low = float(np.percentile(sb_sharpes, 2.5))
        ci_high = float(np.percentile(sb_sharpes, 97.5))

        body += (
            f"{bps:2d} bps     | {pt_sharpe:10.4f} | [{ci_low:7.4f}, {ci_high:7.4f}]           | "
            f"{ann_ret * 100:6.2f}%            | {ann_vol * 100:6.2f}%\n"
        )

        key_numbers[f"sharpe_{bps}bps"] = pt_sharpe
        key_numbers[f"ci_lower_{bps}bps"] = ci_low
        key_numbers[f"ci_upper_{bps}bps"] = ci_high

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T41",
        slug="cost_sweep",
        universe=universe,
        command=f"python -m src.costs.T41_cost_sweep --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Estimate baseline net Sharpe under 0, 5, 10, 20 bps transaction costs with bootstrap CIs.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document net Sharpe and stationary bootstrap CIs across cost levels (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run_t41(args.universe, n_boot=args.n_boot)

