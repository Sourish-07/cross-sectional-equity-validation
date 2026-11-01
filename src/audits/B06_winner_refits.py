"""B06 (P2): Refit each split's N=30 IS-winner (45 fits per universe).
Stores OOS daily returns and daily turnover for transaction-cost evaluation in T42.
"""
import sys
import argparse
import datetime
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler

from src.config import get_universe_config, EMBARGO_DAYS, FEATURE_COLS
from src.reporting import save_report
from src.pipeline.trials import get_trials
from src.pipeline.portfolio import build_weights, compute_turnover, compute_daily_returns, sharpe
from src.pipeline.cpcv_combinatorial import get_combinatorial_cpcv_splits
from src.pipeline.run_cv_multi_trial import carve_time_ordered_is_holdout, draw_tree_sample


def run_b06(universe: str, max_splits: int = 45) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    n30_dir = cfg["multi_trial_n30"]
    out_dir = cfg["features"].parent / "winner_refits_n30"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check N=30 winner table
    combos = sorted(n30_dir.glob("combo_*.parquet"))
    if not combos:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="B06",
            slug="winner_refits",
            universe=universe,
            command=f"python -m src.audits.B06_winner_refits --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Refit each split's IS-winner to evaluate daily OOS returns and turnover.",
            body=f"ERROR: N=30 summaries not found in {n30_dir}",
            key_numbers={"splits": 0},
            criterion="Refitted all completed split IS-winners",
            status="FAIL",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    df_feat = pd.read_parquet(cfg["features"])
    dates = pd.to_datetime(df_feat["date"])
    splits = list(get_combinatorial_cpcv_splits(dates, n_blocks=10, k_test_blocks=2, embargo_days=EMBARGO_DAYS))
    trial_map = {t["trial_id"]: t for t in get_trials(30)}

    X = df_feat[FEATURE_COLS].to_numpy(dtype="float32")
    y = df_feat["target"].to_numpy(dtype="int8")
    ret_fwd = df_feat["ret_fwd"].to_numpy(dtype="float32")

    refit_records = []

    for combo_id, f in enumerate(combos[:max_splits]):
        df_combo = pd.read_parquet(f)
        # Select IS-winner
        winner_row = df_combo.sort_values("is_sharpe", ascending=False).iloc[0]
        winner_id = winner_row["trial_id"]
        trial = trial_map[winner_id]

        train_idx, test_idx, _ = splits[combo_id]
        fit_idx, is_idx = carve_time_ordered_is_holdout(dates, train_idx)
        tree_idx = draw_tree_sample(fit_idx, combo_id)

        scaler = StandardScaler()
        if trial["supports_partial_fit"]:
            model = trial["build"]()
            X_tr = scaler.fit_transform(X[fit_idx])
            model.fit(X_tr, y[fit_idx])
        else:
            X_tr = scaler.fit_transform(X[tree_idx])
            model = trial["build"]()
            model.fit(X_tr, y[tree_idx])

        X_te = scaler.transform(X[test_idx])
        p_oos = model.predict_proba(X_te)[:, 1].astype("float64")

        # Create OOS test portfolio dataframe
        df_test = pd.DataFrame({
            "date": df_feat["date"].iloc[test_idx].values,
            "ticker": df_feat["ticker"].iloc[test_idx].values,
            "pred": p_oos,
            "ret_fwd": ret_fwd[test_idx],
        })
        df_test["w"] = build_weights(df_test)
        daily_turnover = compute_turnover(df_test)
        daily_ret_gross = compute_daily_returns(df_test, cost_per_turnover=0.0)
        daily_ret_5bps = compute_daily_returns(df_test, cost_per_turnover=0.0005, turnover=daily_turnover)
        daily_ret_10bps = compute_daily_returns(df_test, cost_per_turnover=0.0010, turnover=daily_turnover)

        sh_gross = sharpe(daily_ret_gross)
        sh_5bps = sharpe(daily_ret_5bps)
        sh_10bps = sharpe(daily_ret_10bps)
        mean_turnover = float(daily_turnover.mean())

        refit_records.append({
            "combo_id": combo_id,
            "winner_trial": winner_id,
            "is_sharpe": float(winner_row["is_sharpe"]),
            "oos_sharpe_gross": sh_gross,
            "oos_sharpe_5bps": sh_5bps,
            "oos_sharpe_10bps": sh_10bps,
            "mean_turnover": mean_turnover,
        })

    df_out = pd.DataFrame(refit_records)
    summary_path = out_dir / "winner_refits_summary.parquet"
    df_out.to_parquet(summary_path, index=False)

    body = f"""B06 Winner Refits Completed:
Refitted {len(df_out)} IS-winners.
Mean OOS Sharpe (Gross): {df_out['oos_sharpe_gross'].mean():.4f}
Mean OOS Sharpe (5 bps): {df_out['oos_sharpe_5bps'].mean():.4f}
Mean OOS Sharpe (10 bps): {df_out['oos_sharpe_10bps'].mean():.4f}
Mean Daily Turnover: {df_out['mean_turnover'].mean():.4f}
"""

    key_numbers = {
        "n_refits": len(df_out),
        "mean_oos_sharpe_gross": float(df_out["oos_sharpe_gross"].mean()),
        "mean_oos_sharpe_5bps": float(df_out["oos_sharpe_5bps"].mean()),
        "mean_oos_sharpe_10bps": float(df_out["oos_sharpe_10bps"].mean()),
        "mean_turnover": float(df_out["mean_turnover"].mean()),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B06",
        slug="winner_refits",
        universe=universe,
        command=f"python -m src.audits.B06_winner_refits --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Refit each split's IS-winner to evaluate daily OOS returns and turnover.",
        body=body,
        key_numbers=key_numbers,
        criterion="Successfully refitted IS-winners and computed net Sharpe across all completed splits",
        status="PASS",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--max-splits", type=int, default=45)
    args = parser.parse_args()
    run_b06(args.universe, max_splits=args.max_splits)
