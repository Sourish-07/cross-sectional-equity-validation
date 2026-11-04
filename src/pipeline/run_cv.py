"""Single-model 20-fold out-of-fold cross-validation and fold-score evaluation.
Provides in-memory path and bounded-memory streaming path for full universe.
"""
import argparse
from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import get_universe_config, FEATURE_COLS, EMBARGO_DAYS
from src.pipeline.validation import get_cpcv_splits
from src.pipeline.portfolio import build_weights, compute_daily_returns, sharpe, stream_portfolio_sharpe


def run_cv_in_memory(
    features_path: Path,
    predictions_path: Path,
    output_fold_results: Path,
) -> pd.DataFrame:
    """Executes 20-fold CV in-memory on features dataframe."""
    df = pd.read_parquet(features_path)
    dates = pd.to_datetime(df["date"])
    X = df[FEATURE_COLS].to_numpy(dtype="float32")
    y = df["target"].to_numpy(dtype="int8")

    preds = np.empty(len(df), dtype="float32")
    preds[:] = np.nan

    fold_metrics = []
    splits = list(get_cpcv_splits(dates, n_splits=20, embargo_days=EMBARGO_DAYS))

    for fold_id, (train_idx, test_idx) in enumerate(splits, 1):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])

        model = SGDClassifier(
            loss="log_loss", penalty="l2", alpha=1e-4, max_iter=1,
            learning_rate="optimal", warm_start=True, random_state=42
        )
        model.fit(X_train, y[train_idx])

        p_test = model.predict_proba(X_test)[:, 1].astype("float32")
        preds[test_idx] = p_test

        p_train = model.predict_proba(X_train)[:, 1].astype("float32")

        auc = float(roc_auc_score(y[test_idx], p_test))
        # Fold level portfolio Sharpe
        oos_sharpe = stream_portfolio_sharpe(dates.iloc[test_idx].values, p_test, df["ret_fwd"].iloc[test_idx].values)
        is_sharpe = stream_portfolio_sharpe(dates.iloc[train_idx].values, p_train, df["ret_fwd"].iloc[train_idx].values)

        fold_metrics.append({
            "fold": fold_id,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "auc": auc,
            "is_sharpe": is_sharpe,
            "oos_sharpe": oos_sharpe,
        })

    # Save predictions
    df_pred = pd.DataFrame({
        "date": df["date"],
        "ticker": df["ticker"].astype("string"),
        "pred": preds,
    })
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    df_pred.to_parquet(predictions_path, index=False)

    df_folds = pd.DataFrame(fold_metrics)
    output_fold_results.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_parquet(output_fold_results, index=False)
    return df_folds


def run_cv_streaming(
    features_path: Path,
    predictions_path: Path,
    work_dir: Path,
    output_fold_results: Path,
    chunk_size: int = 2_000_000,
) -> pd.DataFrame:
    """Executes 20-fold CV using bounded-memory disk-backed arrays."""
    work_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(features_path)
    n = pf.metadata.num_rows

    # Prepare memmaps if not present
    x_path = work_dir / "x.npy"
    y_path = work_dir / "y.npy"
    dates_path = work_dir / "dates.npy"

    cache_valid = False
    if x_path.exists() and y_path.exists() and dates_path.exists():
        try:
            x_test = np.load(x_path, mmap_mode="r")
            dates_test = np.load(dates_path, mmap_mode="r")
            if x_test.shape == (n, 8) and dates_test.shape == (n,):
                cache_valid = True
        except Exception:
            cache_valid = False

    if not cache_valid:
        x = np.lib.format.open_memmap(x_path, mode="w+", dtype="float32", shape=(n, 8))
        y = np.lib.format.open_memmap(y_path, mode="w+", dtype="int8", shape=(n,))
        dates = np.lib.format.open_memmap(dates_path, mode="w+", dtype="int64", shape=(n,))
        pos = 0
        for batch in pf.iter_batches(batch_size=200_000, columns=["date", "target"] + FEATURE_COLS):
            d = batch.to_pandas()
            end = pos + len(d)
            x[pos:end] = d[FEATURE_COLS].to_numpy(dtype="float32")
            y[pos:end] = d["target"].to_numpy(dtype="int8")
            dates[pos:end] = d["date"].to_numpy(dtype="datetime64[ns]").view("int64")
            pos = end
        for arr in (x, y, dates):
            arr.flush()
    else:
        x = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        dates = np.load(dates_path, mmap_mode="r")

    ret_cache_valid = False
    if ret_path.exists():
        try:
            ret_test = np.load(ret_path, mmap_mode="r")
            if ret_test.shape == (n,):
                ret_cache_valid = True
        except Exception:
            ret_cache_valid = False

    if not ret_cache_valid:
        ret = np.lib.format.open_memmap(ret_path, mode="w+", dtype="float32", shape=(n,))
        pos = 0
        for batch in pf.iter_batches(batch_size=200_000, columns=["ret_fwd"]):
            end = pos + batch.num_rows
            ret[pos:end] = batch.column(0).to_numpy()
            pos = end
        ret.flush()
    else:
        ret = np.load(ret_path, mmap_mode="r")

    order = np.argsort(dates.view("datetime64[ns]"), kind="quicksort")
    sorted_dates = dates[order]
    unique, first, counts = np.unique(sorted_dates, return_index=True, return_counts=True)
    cumulative = counts.cumsum()
    edges = np.searchsorted(cumulative, np.linspace(0, n, 20 + 1)[1:-1])
    blocks = np.split(np.arange(len(unique)), edges)

    preds = np.lib.format.open_memmap(work_dir / "predictions.npy", mode="w+", dtype="float32", shape=(n,))
    preds[:] = np.nan

    fold_metrics = []
    embargo_ns = EMBARGO_DAYS * 86_400_000_000_000

    for fold_id, block in enumerate(blocks, 1):
        start, stop = first[block[0]], first[block[-1]] + counts[block[-1]]
        lo = unique[block[0]] - embargo_ns
        hi = unique[block[-1]] + embargo_ns
        left = int(np.searchsorted(sorted_dates, lo, side="left"))
        right = int(np.searchsorted(sorted_dates, hi, side="right"))

        # Train indices
        scaler = StandardScaler()
        model = SGDClassifier(
            loss="log_loss", penalty="l2", alpha=1e-4, max_iter=1,
            learning_rate="optimal", warm_start=True, random_state=42
        )

        total_train = left + n - right
        # Pass 1: Scaler
        for s in range(0, total_train, chunk_size):
            e = min(s + chunk_size, total_train)
            idx1 = np.arange(s, min(e, left)) if s < left else np.empty(0, dtype=int)
            idx2 = np.arange(right + max(s - left, 0), right + max(e - left, 0)) if e > left else np.empty(0, dtype=int)
            b_idx = np.concatenate([idx1, idx2])
            scaler.partial_fit(x[order[b_idx]])

        # Pass 2: SGD fit
        for s in range(0, total_train, chunk_size):
            e = min(s + chunk_size, total_train)
            idx1 = np.arange(s, min(e, left)) if s < left else np.empty(0, dtype=int)
            idx2 = np.arange(right + max(s - left, 0), right + max(e - left, 0)) if e > left else np.empty(0, dtype=int)
            b_idx = np.concatenate([idx1, idx2])
            model.partial_fit(scaler.transform(x[order[b_idx]]), y[order[b_idx]], classes=np.array([0, 1]))

        # Predict OOS
        test_slice = np.arange(start, stop)
        p_test = np.empty(len(test_slice), dtype="float32")
        for s in range(0, len(test_slice), 200_000):
            e = min(s + 200_000, len(test_slice))
            raw = order[test_slice[s:e]]
            p_test[s:e] = model.predict_proba(scaler.transform(x[raw]))[:, 1].astype("float32")

        preds[order[test_slice]] = p_test

        raw_test = order[test_slice]
        auc = float(roc_auc_score(y[raw_test], p_test))
        oos_sharpe = stream_portfolio_sharpe(sorted_dates[test_slice], p_test, ret[raw_test])

        fold_metrics.append({
            "fold": fold_id,
            "n_train": total_train,
            "n_test": len(test_slice),
            "auc": auc,
            "is_sharpe": np.nan,
            "oos_sharpe": oos_sharpe,
        })
        print(f"Fold {fold_id}: AUC={auc:.4f}, OOS Sharpe={oos_sharpe:.3f}")

    preds.flush()

    # Save predictions.parquet
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    pos = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=["date", "ticker"]):
        d = batch.to_pandas()
        end = pos + len(d)
        d["pred"] = preds[pos:end]
        d["ticker"] = d["ticker"].astype("string")
        tbl = pa.Table.from_pandas(d[["date", "ticker", "pred"]], preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(predictions_path, tbl.schema, compression="snappy")
        writer.write_table(tbl)
        pos = end
    if writer is not None:
        writer.close()

    df_folds = pd.DataFrame(fold_metrics)
    output_fold_results.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_parquet(output_fold_results, index=False)
    return df_folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()

    cfg = get_universe_config(args.universe)
    fold_results_path = cfg["features"].parent / "fold_results.parquet"

    if cfg["is_bounded_memory"]:
        run_cv_streaming(
            features_path=cfg["features"],
            predictions_path=cfg["predictions"],
            work_dir=cfg["cv_work"],
            output_fold_results=fold_results_path,
        )
    else:
        run_cv_in_memory(
            features_path=cfg["features"],
            predictions_path=cfg["predictions"],
            output_fold_results=fold_results_path,
        )


if __name__ == "__main__":
    main()

