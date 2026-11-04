"""B06 (P2): Refit each split's N=30 IS-winner (45 fits per universe).
Uses the exact same training schedule, scaler, and seed as run_cv_multi_trial.py.
Verifies that the refitted winner's gross OOS Sharpe matches combo_*.parquet within 1e-6.
Stores OOS daily portfolio returns and daily turnover for transaction-cost evaluation in T42.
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

from src.config import get_universe_config, EMBARGO_DAYS, FEATURE_COLS, MASTER_SEED
from src.reporting import save_report
from src.pipeline.trials import get_trials
from src.pipeline.portfolio import build_weights, compute_turnover, compute_daily_returns, sharpe, stream_portfolio_sharpe
from src.pipeline.cpcv_combinatorial import get_combinatorial_cpcv_splits
from src.pipeline.run_cv_multi_trial import carve_time_ordered_is_holdout, draw_tree_sample, CHUNK_SIZE


def run_b06(universe: str, max_splits: int = 45) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    n30_dir = cfg["multi_trial_n30"]
    out_dir = cfg["features"].parent / "winner_refits_n30"
    out_dir.mkdir(parents=True, exist_ok=True)

    combos = sorted(n30_dir.glob("combo_*.parquet"))
    if not combos or len(combos) < max_splits:
        print(f"[{universe.upper()}] Only {len(combos)}/45 N=30 combos available. B06 requires all 45.")
        return

    trial_map = {t["trial_id"]: t for t in get_trials(30)}
    refit_records = []
    max_refit_discrepancy = 0.0

    is_streaming = cfg.get("is_bounded_memory", False) and (cfg["cv_work"] / "x.npy").exists()

    if is_streaming:
        work_dir = cfg["cv_work"]
        x = np.load(work_dir / "x.npy", mmap_mode="r")
        y = np.load(work_dir / "y.npy", mmap_mode="r")
        ret_fwd = np.load(work_dir / "ret_fwd.npy", mmap_mode="r")
        dates_raw = np.load(work_dir / "dates.npy", mmap_mode="r")
        df_meta = pd.read_parquet(cfg["features"], columns=["date", "ticker"])
        ticker_arr = df_meta["ticker"].values
        date_arr = df_meta["date"].values

        order = np.argsort(dates_raw.view("datetime64[ns]"), kind="quicksort")
        sorted_dates = dates_raw[order]
        unique, counts = np.unique(sorted_dates, return_counts=True)
        cumulative = counts.cumsum()
        edges = np.searchsorted(cumulative, np.linspace(0, cumulative[-1], 10 + 1)[1:-1])
        blocks = np.split(np.arange(len(unique)), edges)
        all_chosen = list(combinations(range(10), 2))
        day_ns = 86_400_000_000_000
        embargo_ns = EMBARGO_DAYS * day_ns

        for combo_id in range(min(max_splits, len(combos))):
            f = n30_dir / f"combo_{combo_id:03d}.parquet"
            df_combo = pd.read_parquet(f)
            winner_row = df_combo.sort_values("is_sharpe", ascending=False).iloc[0]
            winner_id = winner_row["trial_id"]
            trial = trial_map[winner_id]

            chosen = all_chosen[combo_id]
            test_mask = np.zeros(len(unique), dtype=bool)
            train_mask = np.ones(len(unique), dtype=bool)
            for b_id in chosen:
                block = blocks[b_id]
                test_mask[block] = True
                train_mask &= (unique < unique[block[0]] - embargo_ns) | (unique > unique[block[-1]] + embargo_ns)

            cum_train = np.cumsum(counts * train_mask)
            cutoff_pos = np.searchsorted(cum_train, cum_train[-1] * 0.80)
            is_day = train_mask & (unique >= unique[cutoff_pos])
            fit_day = train_mask & (unique < unique[cutoff_pos] - embargo_ns)

            fit_idx = np.flatnonzero(np.repeat(fit_day, counts))
            test_idx = np.flatnonzero(np.repeat(test_mask, counts))
            raw_test = order[test_idx]

            model = trial["build"]()
            if trial["supports_partial_fit"]:
                scaler = StandardScaler()
                for s in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = order[fit_idx[s: s + CHUNK_SIZE]]
                    scaler.partial_fit(x[idx])
                for s in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = order[fit_idx[s: s + CHUNK_SIZE]]
                    model.partial_fit(scaler.transform(x[idx]), y[idx], classes=np.array([0, 1]))

                X_test = np.empty((len(test_idx), x.shape[1]), dtype="float32")
                for s in range(0, len(test_idx), 500_000):
                    raw_sub = raw_test[s: s + 500_000]
                    X_test[s: s + len(raw_sub)] = scaler.transform(x[raw_sub]).astype("float32")
            else:
                tree_fit_idx = draw_tree_sample(fit_idx, combo_id, seed=MASTER_SEED)
                idx_tree = order[tree_fit_idx]
                scaler = StandardScaler()
                X_tree_scaled = scaler.fit_transform(x[idx_tree]).astype("float32")
                model.fit(X_tree_scaled, y[idx_tree])

                X_test = np.empty((len(test_idx), x.shape[1]), dtype="float32")
                for s in range(0, len(test_idx), 500_000):
                    raw_sub = raw_test[s: s + 500_000]
                    X_test[s: s + len(raw_sub)] = scaler.transform(x[raw_sub]).astype("float32")

            p_oos = model.predict_proba(X_test)[:, 1].astype("float32")

            # Verify Sharpe against stored combo
            sh_stream = stream_portfolio_sharpe(sorted_dates[test_idx], p_oos, ret_fwd[raw_test])
            diff_sh = abs(sh_stream - winner_row["oos_sharpe"])
            if diff_sh > max_refit_discrepancy:
                max_refit_discrepancy = diff_sh

            # Create test panel for turnover and net return computation
            df_test = pd.DataFrame({
                "date": date_arr[raw_test],
                "ticker": ticker_arr[raw_test],
                "pred": p_oos,
                "ret_fwd": ret_fwd[raw_test],
            })
            df_test["w"] = build_weights(df_test)
            daily_turnover = compute_turnover(df_test)
            daily_ret_gross = compute_daily_returns(df_test, cost_per_turnover=0.0)
            daily_ret_5bps = compute_daily_returns(df_test, cost_per_turnover=0.0005, turnover=daily_turnover)
            daily_ret_10bps = compute_daily_returns(df_test, cost_per_turnover=0.0010, turnover=daily_turnover)
            daily_ret_20bps = compute_daily_returns(df_test, cost_per_turnover=0.0020, turnover=daily_turnover)

            refit_records.append({
                "combo_id": combo_id,
                "winner_trial": winner_id,
                "is_sharpe": float(winner_row["is_sharpe"]),
                "oos_sharpe_gross": float(sharpe(daily_ret_gross)),
                "oos_sharpe_5bps": float(sharpe(daily_ret_5bps)),
                "oos_sharpe_10bps": float(sharpe(daily_ret_10bps)),
                "oos_sharpe_20bps": float(sharpe(daily_ret_20bps)),
                "mean_turnover": float(daily_turnover.mean()),
                "verification_diff": diff_sh,
            })

    else:
        df_feat = pd.read_parquet(cfg["features"])
        dates = pd.to_datetime(df_feat["date"])
        X = df_feat[FEATURE_COLS].to_numpy(dtype="float32")
        y = df_feat["target"].to_numpy(dtype="int8")
        ret_fwd = df_feat["ret_fwd"].to_numpy(dtype="float32")
        ticker_arr = df_feat["ticker"].values
        date_arr = df_feat["date"].values

        splits = list(get_combinatorial_cpcv_splits(dates, n_blocks=10, k_test_blocks=2, embargo_days=EMBARGO_DAYS))

        for combo_id in range(min(max_splits, len(combos))):
            f = n30_dir / f"combo_{combo_id:03d}.parquet"
            df_combo = pd.read_parquet(f)
            winner_row = df_combo.sort_values("is_sharpe", ascending=False).iloc[0]
            winner_id = winner_row["trial_id"]
            trial = trial_map[winner_id]

            train_idx, test_idx, _ = splits[combo_id]
            fit_idx, is_idx = carve_time_ordered_is_holdout(dates, train_idx, is_frac=0.20)

            model = trial["build"]()
            if trial["supports_partial_fit"]:
                scaler = StandardScaler()
                for i in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = fit_idx[i: i + CHUNK_SIZE]
                    scaler.partial_fit(X[idx])
                for i in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = fit_idx[i: i + CHUNK_SIZE]
                    model.partial_fit(scaler.transform(X[idx]), y[idx], classes=np.array([0, 1]))
                X_test = scaler.transform(X[test_idx])
            else:
                tree_fit_idx = draw_tree_sample(fit_idx, combo_id, seed=MASTER_SEED)
                scaler = StandardScaler()
                scaler.partial_fit(X[tree_fit_idx])
                X_tree_fit = scaler.transform(X[tree_fit_idx])
                model.fit(X_tree_fit, y[tree_fit_idx])
                X_test = scaler.transform(X[test_idx])

            p_oos = model.predict_proba(X_test)[:, 1].astype("float32")

            sh_stream = stream_portfolio_sharpe(dates.iloc[test_idx].values, p_oos, ret_fwd[test_idx])
            diff_sh = abs(sh_stream - winner_row["oos_sharpe"])
            if diff_sh > max_refit_discrepancy:
                max_refit_discrepancy = diff_sh

            df_test = pd.DataFrame({
                "date": date_arr[test_idx],
                "ticker": ticker_arr[test_idx],
                "pred": p_oos,
                "ret_fwd": ret_fwd[test_idx],
            })
            df_test["w"] = build_weights(df_test)
            daily_turnover = compute_turnover(df_test)
            daily_ret_gross = compute_daily_returns(df_test, cost_per_turnover=0.0)
            daily_ret_5bps = compute_daily_returns(df_test, cost_per_turnover=0.0005, turnover=daily_turnover)
            daily_ret_10bps = compute_daily_returns(df_test, cost_per_turnover=0.0010, turnover=daily_turnover)
            daily_ret_20bps = compute_daily_returns(df_test, cost_per_turnover=0.0020, turnover=daily_turnover)

            refit_records.append({
                "combo_id": combo_id,
                "winner_trial": winner_id,
                "is_sharpe": float(winner_row["is_sharpe"]),
                "oos_sharpe_gross": float(sharpe(daily_ret_gross)),
                "oos_sharpe_5bps": float(sharpe(daily_ret_5bps)),
                "oos_sharpe_10bps": float(sharpe(daily_ret_10bps)),
                "oos_sharpe_20bps": float(sharpe(daily_ret_20bps)),
                "mean_turnover": float(daily_turnover.mean()),
                "verification_diff": diff_sh,
            })

    df_out = pd.DataFrame(refit_records)
    summary_path = out_dir / "winner_refits_summary.parquet"
    df_out.to_parquet(summary_path, index=False)

    passed = max_refit_discrepancy <= 1e-6

    body = f"""B06 Winner Refits Completed:
Universe: {universe}
Refitted {len(df_out)} of {max_splits} IS-winners using faithful chunked training schedule.
Maximum Discrepancy against stored N=30 OOS Sharpe: {max_refit_discrepancy:.2e} (Criterion: <= 1e-6)

Performance Summary:
- Mean OOS Sharpe (Gross):  {df_out['oos_sharpe_gross'].mean():+.4f} (Median: {df_out['oos_sharpe_gross'].median():+.4f})
- Mean OOS Sharpe (5 bps):  {df_out['oos_sharpe_5bps'].mean():+.4f} (Median: {df_out['oos_sharpe_5bps'].median():+.4f})
- Mean OOS Sharpe (10 bps): {df_out['oos_sharpe_10bps'].mean():+.4f} (Median: {df_out['oos_sharpe_10bps'].median():+.4f})
- Mean OOS Sharpe (20 bps): {df_out['oos_sharpe_20bps'].mean():+.4f} (Median: {df_out['oos_sharpe_20bps'].median():+.4f})
- Mean Daily Turnover:      {df_out['mean_turnover'].mean():.4f}
"""

    key_numbers = {
        "n_refits": len(df_out),
        "max_refit_discrepancy": max_refit_discrepancy,
        "mean_oos_sharpe_gross": float(df_out["oos_sharpe_gross"].mean()),
        "mean_oos_sharpe_5bps": float(df_out["oos_sharpe_5bps"].mean()),
        "mean_oos_sharpe_10bps": float(df_out["oos_sharpe_10bps"].mean()),
        "mean_oos_sharpe_20bps": float(df_out["oos_sharpe_20bps"].mean()),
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
        criterion="Refitted IS-winners match combo_*.parquet within 1e-6 across all splits",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )
    print(f"[{universe.upper()}] B06 complete: status={'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--max-splits", type=int, default=45)
    args = parser.parse_args()
    run_b06(args.universe, max_splits=args.max_splits)
