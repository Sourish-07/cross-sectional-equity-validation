"""Multi-trial combinatorial cross-validation runner (45 splits x N trials).
Split-seeded (default_rng([20261101, combo_id])), checkpointed, hashed,
and bounded-memory for strict host RAM management.
"""
import os
import sys
import time
import json
import psutil
import argparse
import datetime
from pathlib import Path
from itertools import combinations
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import MASTER_SEED, EMBARGO_DAYS, FEATURE_COLS, get_universe_config
from src.pipeline.trials import get_trials
from src.pipeline.portfolio import stream_portfolio_sharpe
from src.pipeline.cpcv_combinatorial import get_combinatorial_cpcv_splits

CHUNK_SIZE = 2_000_000
TREE_SAMPLE_CAP = 500_000
IS_HOLDOUT_FRAC = 0.20


def carve_time_ordered_is_holdout(
    dates: pd.Series,
    train_idx: np.ndarray,
    is_frac: float = IS_HOLDOUT_FRAC,
    embargo_days: int = EMBARGO_DAYS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Splits train_idx into (fit_idx, is_idx) where is_idx is the chronologically
    last is_frac of rows (by cumulative row count), and fit_idx excludes an embargo gap.
    """
    sub_dates = dates.iloc[train_idx]
    order = np.argsort(sub_dates.values, kind="stable")
    train_idx_sorted = train_idx[order]
    sub_dates_sorted = pd.to_datetime(sub_dates.values[order])

    unique_dates, counts = np.unique(sub_dates_sorted.values, return_counts=True)
    cum = np.cumsum(counts)
    total = cum[-1]
    cutoff_target = total * (1.0 - is_frac)
    cutoff_pos = min(int(np.searchsorted(cum, cutoff_target)), len(unique_dates) - 1)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_pos])

    embargo = pd.Timedelta(days=embargo_days)
    is_mask = sub_dates_sorted >= cutoff_date
    fit_mask = sub_dates_sorted < (cutoff_date - embargo)

    is_idx = train_idx_sorted[is_mask]
    fit_idx = train_idx_sorted[fit_mask]
    return fit_idx, is_idx


def draw_tree_sample(fit_idx: np.ndarray, combo_id: int, seed: int = MASTER_SEED) -> np.ndarray:
    """Draws reproducible subsample for tree training using default_rng([seed, combo_id])."""
    if len(fit_idx) <= TREE_SAMPLE_CAP:
        return fit_idx
    rng = np.random.default_rng([seed, int(combo_id)])
    return np.sort(rng.choice(fit_idx, TREE_SAMPLE_CAP, replace=False))


def check_ram_headroom(min_free_mb: float = 400.0):
    """Checks available system RAM and runs garbage collection if tight."""
    import gc
    avail_mb = psutil.virtual_memory().available / (1024 * 1024)
    if avail_mb < min_free_mb:
        gc.collect()
        time.sleep(1.0)


def run_grid_in_memory(
    features_path: Path,
    output_dir: Path,
    n_trials: int = 30,
    max_splits: int = 45,
    is_holdout_frac: float = IS_HOLDOUT_FRAC,
    seed: int = MASTER_SEED,
) -> pd.DataFrame:
    """Executes multi-trial grid on features in memory with trial checkpointing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(features_path)
    dates = pd.to_datetime(df["date"])
    X = df[FEATURE_COLS].to_numpy(dtype="float32")
    y = df["target"].to_numpy(dtype="int8")
    ret_fwd = df["ret_fwd"].to_numpy(dtype="float32")

    trials = get_trials(n_trials)
    splits = list(get_combinatorial_cpcv_splits(dates, n_blocks=10, k_test_blocks=2, embargo_days=EMBARGO_DAYS))

    for combo_id, (train_idx, test_idx, _) in enumerate(splits):
        if combo_id >= max_splits:
            break

        finished_path = output_dir / f"combo_{combo_id:03d}.parquet"
        partial_path = output_dir / f"partial_{combo_id:03d}.parquet"

        if finished_path.exists():
            continue

        start_time = time.time()
        fit_idx, is_idx = carve_time_ordered_is_holdout(dates, train_idx, is_frac=is_holdout_frac)
        tree_fit_idx = draw_tree_sample(fit_idx, combo_id, seed=seed)

        rows = pd.read_parquet(partial_path).to_dict("records") if partial_path.exists() else []
        done = {r["trial_id"] for r in rows}

        for trial in trials:
            if trial["trial_id"] in done:
                continue

            check_ram_headroom()
            scaler = StandardScaler()
            if trial["supports_partial_fit"]:
                model = trial["build"]()
                for i in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = fit_idx[i: i + CHUNK_SIZE]
                    scaler.partial_fit(X[idx])
                for i in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = fit_idx[i: i + CHUNK_SIZE]
                    model.partial_fit(scaler.transform(X[idx]), y[idx], classes=np.array([0, 1]))
            else:
                scaler.partial_fit(X[tree_fit_idx])
                X_scaled_fit = scaler.transform(X[tree_fit_idx])
                model = trial["build"]()
                model.fit(X_scaled_fit, y[tree_fit_idx])

            # Evaluate IS and OOS
            p_is = model.predict_proba(scaler.transform(X[is_idx]))[:, 1]
            p_oos = model.predict_proba(scaler.transform(X[test_idx]))[:, 1]

            is_auc = float(roc_auc_score(y[is_idx], p_is))
            oos_auc = float(roc_auc_score(y[test_idx], p_oos))

            is_sharpe = stream_portfolio_sharpe(dates.iloc[is_idx].values, p_is, ret_fwd[is_idx])
            oos_sharpe = stream_portfolio_sharpe(dates.iloc[test_idx].values, p_oos, ret_fwd[test_idx])

            rows.append({
                "combo_id": combo_id,
                "trial_id": trial["trial_id"],
                "is_auc": is_auc,
                "oos_auc": oos_auc,
                "is_sharpe": is_sharpe,
                "oos_sharpe": oos_sharpe,
            })

            # Checkpoint
            tmp_path = partial_path.with_suffix(".tmp")
            pd.DataFrame(rows).to_parquet(tmp_path, index=False)
            tmp_path.replace(partial_path)

        partial_path.replace(finished_path)
        runtime = time.time() - start_time
        peak_rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        print(f"Split {combo_id:03d} complete: {runtime:.1f}s, peak RSS {peak_rss_mb:.1f} MB")


def run_grid_streaming(
    features_path: Path,
    work_dir: Path,
    output_dir: Path,
    n_trials: int = 30,
    max_splits: int = 45,
    is_holdout_frac: float = IS_HOLDOUT_FRAC,
    seed: int = MASTER_SEED,
) -> None:
    """Bounded-memory grid runner for full universe using disk-backed arrays."""
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.load(work_dir / "x.npy", mmap_mode="r")
    y = np.load(work_dir / "y.npy", mmap_mode="r")
    dates = np.load(work_dir / "dates.npy", mmap_mode="r")
    ret = np.load(work_dir / "ret_fwd.npy", mmap_mode="r")

    order = np.argsort(dates.view("datetime64[ns]"), kind="quicksort")
    sorted_dates = dates[order]
    unique, counts = np.unique(sorted_dates, return_counts=True)
    cumulative = counts.cumsum()
    edges = np.searchsorted(cumulative, np.linspace(0, cumulative[-1], 10 + 1)[1:-1])
    blocks = np.split(np.arange(len(unique)), edges)

    trials = get_trials(n_trials)
    day_ns = 86_400_000_000_000
    embargo_ns = EMBARGO_DAYS * day_ns

    for combo_id, chosen in enumerate(combinations(range(10), 2)):
        if combo_id >= max_splits:
            break

        finished_path = output_dir / f"combo_{combo_id:03d}.parquet"
        partial_path = output_dir / f"partial_{combo_id:03d}.parquet"

        if finished_path.exists():
            continue

        start_time = time.time()
        test_mask = np.zeros(len(unique), dtype=bool)
        train_mask = np.ones(len(unique), dtype=bool)

        for b_id in chosen:
            block = blocks[b_id]
            test_mask[block] = True
            train_mask &= (unique < unique[block[0]] - embargo_ns) | (unique > unique[block[-1]] + embargo_ns)

        cum_train = np.cumsum(counts * train_mask)
        cutoff_pos = np.searchsorted(cum_train, cum_train[-1] * (1.0 - is_holdout_frac))
        is_day = train_mask & (unique >= unique[cutoff_pos])
        fit_day = train_mask & (unique < unique[cutoff_pos] - embargo_ns)

        fit_idx = np.flatnonzero(np.repeat(fit_day, counts))
        is_idx = np.flatnonzero(np.repeat(is_day, counts))
        test_idx = np.flatnonzero(np.repeat(test_mask, counts))

        tree_fit_idx = draw_tree_sample(fit_idx, combo_id, seed=seed)

        rows = pd.read_parquet(partial_path).to_dict("records") if partial_path.exists() else []
        done = {r["trial_id"] for r in rows}

        for trial in trials:
            if trial["trial_id"] in done:
                continue

            check_ram_headroom()
            scaler = StandardScaler()
            model = trial["build"]()

            if trial["supports_partial_fit"]:
                for s in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = order[fit_idx[s: s + CHUNK_SIZE]]
                    scaler.partial_fit(x[idx])
                for s in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = order[fit_idx[s: s + CHUNK_SIZE]]
                    model.partial_fit(scaler.transform(x[idx]), y[idx], classes=np.array([0, 1]))
            else:
                idx = order[tree_fit_idx]
                scaler.partial_fit(x[idx])
                model.fit(scaler.transform(x[idx]), y[idx])

            # Predict IS and OOS in chunks
            metrics = []
            for sub_idx in (is_idx, test_idx):
                p = np.empty(len(sub_idx), dtype="float32")
                for s in range(0, len(sub_idx), 200_000):
                    raw = order[sub_idx[s: s + 200_000]]
                    p[s: s + len(raw)] = model.predict_proba(scaler.transform(x[raw]))[:, 1].astype("float32")
                raw_full = order[sub_idx]
                auc = float(roc_auc_score(y[raw_full], p))
                sh = stream_portfolio_sharpe(sorted_dates[sub_idx], p, ret[raw_full])
                metrics.extend([auc, sh])

            rows.append({
                "combo_id": combo_id,
                "trial_id": trial["trial_id"],
                "is_auc": metrics[0],
                "is_sharpe": metrics[1],
                "oos_auc": metrics[2],
                "oos_sharpe": metrics[3],
            })

            tmp_path = partial_path.with_suffix(".tmp")
            pd.DataFrame(rows).to_parquet(tmp_path, index=False)
            tmp_path.replace(partial_path)

        partial_path.replace(finished_path)
        runtime = time.time() - start_time
        peak_rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        print(f"Split {combo_id:03d} complete: {runtime:.1f}s, peak RSS {peak_rss_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--max-splits", type=int, default=45)
    parser.add_argument("--is-holdout-frac", type=float, default=IS_HOLDOUT_FRAC)
    args = parser.parse_args()

    cfg = get_universe_config(args.universe)
    out_dir = cfg["features"].parent / f"multi_trial_summaries_n{args.trials}"

    if cfg["is_bounded_memory"]:
        run_grid_streaming(
            features_path=cfg["features"],
            work_dir=cfg["cv_work"],
            output_dir=out_dir,
            n_trials=args.trials,
            max_splits=args.max_splits,
            is_holdout_frac=args.is_holdout_frac,
            seed=MASTER_SEED,
        )
    else:
        run_grid_in_memory(
            features_path=cfg["features"],
            output_dir=out_dir,
            n_trials=args.trials,
            max_splits=args.max_splits,
            is_holdout_frac=args.is_holdout_frac,
            seed=MASTER_SEED,
        )


if __name__ == "__main__":
    main()
