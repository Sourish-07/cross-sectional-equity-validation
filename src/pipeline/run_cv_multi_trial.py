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

        # Lazy caches for combo
        scaler_linear = None
        scaler_tree = None
        X_tree_scaled = None
        X_is_linear = None
        X_test_linear = None
        X_is_tree = None
        X_test_tree = None

        for trial in trials:
            if trial["trial_id"] in done:
                continue

            check_ram_headroom()
            if trial["supports_partial_fit"]:
                if scaler_linear is None:
                    scaler_linear = StandardScaler()
                    for i in range(0, len(fit_idx), CHUNK_SIZE):
                        idx = fit_idx[i: i + CHUNK_SIZE]
                        scaler_linear.partial_fit(X[idx])
                model = trial["build"]()
                for i in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = fit_idx[i: i + CHUNK_SIZE]
                    model.partial_fit(scaler_linear.transform(X[idx]), y[idx], classes=np.array([0, 1]))

                if X_is_linear is None:
                    X_is_linear = scaler_linear.transform(X[is_idx])
                if X_test_linear is None:
                    X_test_linear = scaler_linear.transform(X[test_idx])
                p_is = model.predict_proba(X_is_linear)[:, 1]
                p_oos = model.predict_proba(X_test_linear)[:, 1]
            else:
                if scaler_tree is None:
                    scaler_tree = StandardScaler()
                    scaler_tree.partial_fit(X[tree_fit_idx])
                    X_tree_scaled = scaler_tree.transform(X[tree_fit_idx])
                model = trial["build"]()
                model.fit(X_tree_scaled, y[tree_fit_idx])

                if X_is_tree is None:
                    X_is_tree = scaler_tree.transform(X[is_idx])
                if X_test_tree is None:
                    X_test_tree = scaler_tree.transform(X[test_idx])
                p_is = model.predict_proba(X_is_tree)[:, 1]
                p_oos = model.predict_proba(X_test_tree)[:, 1]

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
            for attempt in range(10):
                try:
                    tmp_path.replace(partial_path)
                    break
                except PermissionError:
                    time.sleep(0.5)

        for attempt in range(10):
            try:
                partial_path.replace(finished_path)
                break
            except PermissionError:
                time.sleep(0.5)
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

        # Lazy caches for combo to eliminate redundant scaling and disk reads
        scaler_linear = None
        scaler_tree = None
        X_tree_scaled = None
        y_tree = None
        X_is_linear_scaled = None
        X_test_linear_scaled = None
        X_is_tree_scaled = None
        X_test_tree_scaled = None

        raw_is = order[is_idx]
        raw_test = order[test_idx]
        y_is = y[raw_is]
        y_test = y[raw_test]
        ret_is = ret[raw_is]
        ret_test = ret[raw_test]
        dates_is = sorted_dates[is_idx]
        dates_test = sorted_dates[test_idx]

        for trial in trials:
            if trial["trial_id"] in done:
                continue

            check_ram_headroom()
            model = trial["build"]()

            if trial["supports_partial_fit"]:
                if scaler_linear is None:
                    scaler_linear = StandardScaler()
                    for s in range(0, len(fit_idx), CHUNK_SIZE):
                        idx = order[fit_idx[s: s + CHUNK_SIZE]]
                        scaler_linear.partial_fit(x[idx])

                for s in range(0, len(fit_idx), CHUNK_SIZE):
                    idx = order[fit_idx[s: s + CHUNK_SIZE]]
                    model.partial_fit(scaler_linear.transform(x[idx]), y[idx], classes=np.array([0, 1]))

                if X_is_linear_scaled is None:
                    X_is_linear_scaled = np.empty((len(is_idx), x.shape[1]), dtype="float32")
                    for s in range(0, len(is_idx), 500_000):
                        raw_sub = raw_is[s: s + 500_000]
                        X_is_linear_scaled[s: s + len(raw_sub)] = scaler_linear.transform(x[raw_sub]).astype("float32")

                if X_test_linear_scaled is None:
                    X_test_linear_scaled = np.empty((len(test_idx), x.shape[1]), dtype="float32")
                    for s in range(0, len(test_idx), 500_000):
                        raw_sub = raw_test[s: s + 500_000]
                        X_test_linear_scaled[s: s + len(raw_sub)] = scaler_linear.transform(x[raw_sub]).astype("float32")

                p_is = model.predict_proba(X_is_linear_scaled)[:, 1].astype("float32")
                p_test = model.predict_proba(X_test_linear_scaled)[:, 1].astype("float32")

            else:
                if scaler_tree is None:
                    idx = order[tree_fit_idx]
                    scaler_tree = StandardScaler()
                    X_tree_scaled = scaler_tree.fit_transform(x[idx]).astype("float32")
                    y_tree = y[idx]

                model.fit(X_tree_scaled, y_tree)

                if X_is_tree_scaled is None:
                    X_is_tree_scaled = np.empty((len(is_idx), x.shape[1]), dtype="float32")
                    for s in range(0, len(is_idx), 500_000):
                        raw_sub = raw_is[s: s + 500_000]
                        X_is_tree_scaled[s: s + len(raw_sub)] = scaler_tree.transform(x[raw_sub]).astype("float32")

                if X_test_tree_scaled is None:
                    X_test_tree_scaled = np.empty((len(test_idx), x.shape[1]), dtype="float32")
                    for s in range(0, len(test_idx), 500_000):
                        raw_sub = raw_test[s: s + 500_000]
                        X_test_tree_scaled[s: s + len(raw_sub)] = scaler_tree.transform(x[raw_sub]).astype("float32")

                p_is = model.predict_proba(X_is_tree_scaled)[:, 1].astype("float32")
                p_test = model.predict_proba(X_test_tree_scaled)[:, 1].astype("float32")

            is_auc = float(roc_auc_score(y_is, p_is))
            is_sharpe = stream_portfolio_sharpe(dates_is, p_is, ret_is)
            oos_auc = float(roc_auc_score(y_test, p_test))
            oos_sharpe = stream_portfolio_sharpe(dates_test, p_test, ret_test)

            rows.append({
                "combo_id": combo_id,
                "trial_id": trial["trial_id"],
                "is_auc": is_auc,
                "is_sharpe": is_sharpe,
                "oos_auc": oos_auc,
                "oos_sharpe": oos_sharpe,
            })

            tmp_path = partial_path.with_suffix(".tmp")
            pd.DataFrame(rows).to_parquet(tmp_path, index=False)
            tmp_path.replace(partial_path)

        del scaler_linear, scaler_tree, X_tree_scaled, y_tree
        del X_is_linear_scaled, X_test_linear_scaled, X_is_tree_scaled, X_test_tree_scaled
        del raw_is, raw_test, y_is, y_test, ret_is, ret_test, dates_is, dates_test
        import gc
        gc.collect()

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
