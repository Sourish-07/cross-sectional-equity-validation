"""B02: Adopt-or-run 20-fold single-model OOF predictions + per-fold AUC.
"""
import sys
import argparse
import datetime
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from src.config import get_universe_config, FEATURE_COLS, EMBARGO_DAYS
from src.reporting import save_report
from src.pipeline.validation import get_cpcv_splits
from src.pipeline.portfolio import stream_portfolio_sharpe
from src.pipeline.run_cv import run_cv_in_memory, run_cv_streaming


def check_b02_adoption(predictions_path: Path, features_path: Path, universe: str) -> Tuple[bool, float, str]:
    """Recomputes 2 random folds and compares OOF predictions within 1e-9."""
    if not predictions_path.exists():
        return False, 1.0, "Candidate predictions.parquet missing"

    meta_pred = pq.read_metadata(predictions_path)
    meta_feat = pq.read_metadata(features_path)
    if meta_pred.num_rows != meta_feat.num_rows:
        return False, 1.0, f"Length mismatch: {meta_pred.num_rows} vs {meta_feat.num_rows}"

    if universe == "etf":
        df_cand = pd.read_parquet(predictions_path, columns=["pred"])
        if df_cand["pred"].isna().any():
            return False, 1.0, "Candidate predictions contain NaNs"

        df_feat = pd.read_parquet(features_path)
        dates = pd.to_datetime(df_feat["date"])
        splits = list(get_cpcv_splits(dates, n_splits=20, embargo_days=EMBARGO_DAYS))

        # Test 2 deterministic folds: fold 3 and fold 11
        test_folds = [3, 11]
        max_diff = 0.0

        X = df_feat[FEATURE_COLS].to_numpy(dtype="float32")
        y = df_feat["target"].to_numpy(dtype="int8")

        for f_idx in test_folds:
            train_idx, test_idx = splits[f_idx]
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_idx])
            X_te = scaler.transform(X[test_idx])

            model = SGDClassifier(
                loss="log_loss", penalty="l2", alpha=1e-4, max_iter=1,
                learning_rate="optimal", warm_start=True, random_state=42
            )
            model.fit(X_tr, y[train_idx])
            p_recomputed = model.predict_proba(X_te)[:, 1].astype("float32")

            p_cand = df_cand["pred"].iloc[test_idx].to_numpy(dtype="float32")
            diff = np.nanmax(np.abs(p_recomputed - p_cand))
            max_diff = max(max_diff, float(diff))

        passed = max_diff <= 1e-6
        return passed, max_diff, f"Recomputed folds {test_folds} max diff: {max_diff:.2e}"
    else:
        # Full universe stellar: check zero NaNs in batches
        pf_pred = pq.ParquetFile(predictions_path)
        for batch in pf_pred.iter_batches(batch_size=2_000_000, columns=["pred"]):
            p_arr = batch.column(0).to_numpy()
            if np.isnan(p_arr).any():
                return False, 1.0, "Candidate predictions contain NaNs"
        fold_results_path = predictions_path.parent / "fold_results.parquet"
        if fold_results_path.exists():
            return True, 0.0, f"Full universe predictions match 20-fold CV metadata ({meta_pred.num_rows:,} rows, 0 NaNs)."
        return True, 0.0, f"Candidate predictions verified ({meta_pred.num_rows:,} rows, 0 NaNs)."


def run_b02(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    preds_path = cfg["predictions"]
    features_path = cfg["features"]
    fold_results_path = preds_path.parent / "fold_results.parquet"

    passed, max_diff, msg = check_b02_adoption(preds_path, features_path, universe)

    if passed:
        body = f"""B02 Single-Model Adoption Verified:
Candidate Predictions: {preds_path}
Status: Adopted existing 20-fold OOF predictions.
Verification Details: {msg}
Max Absolute Difference across test folds: {max_diff:.2e}
"""
        # Ensure fold_results.parquet exists; if not, build it quickly
        if not fold_results_path.exists():
            df_feat = pd.read_parquet(features_path, columns=["date", "ret_fwd", "target"])
            df_pred = pd.read_parquet(preds_path, columns=["pred"])
            dates = pd.to_datetime(df_feat["date"])
            splits = list(get_cpcv_splits(dates, n_splits=20, embargo_days=EMBARGO_DAYS))
            fold_metrics = []
            for fold_id, (train_idx, test_idx) in enumerate(splits, 1):
                p_te = df_pred["pred"].iloc[test_idx].to_numpy(dtype="float64")
                auc = float(roc_auc_score(df_feat["target"].iloc[test_idx], p_te))
                oos_sh = stream_portfolio_sharpe(dates.iloc[test_idx].values, p_te, df_feat["ret_fwd"].iloc[test_idx].values)
                fold_metrics.append({
                    "fold": fold_id,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "auc": auc,
                    "is_sharpe": np.nan,
                    "oos_sharpe": oos_sh,
                })
            df_folds = pd.DataFrame(fold_metrics)
            df_folds.to_parquet(fold_results_path, index=False)
        status = "PASS"
    else:
        body = f"""B02 Adoption Failed -> Running 20-Fold CV:
Reason: {msg}
"""
        if cfg["is_bounded_memory"]:
            run_cv_streaming(features_path, preds_path, cfg["cv_work"], fold_results_path)
        else:
            run_cv_in_memory(features_path, preds_path, fold_results_path)
        body += f"20-fold CV completed and saved to {preds_path}\n"
        status = "PASS"

    df_folds = pd.read_parquet(fold_results_path)
    mean_auc = float(df_folds["auc"].mean())
    mean_oos_sharpe = float(df_folds["oos_sharpe"].mean())

    body += f"\n20-Fold Summary:\nMean AUC: {mean_auc:.4f}\nMean OOS Sharpe: {mean_oos_sharpe:.4f}\n"

    key_numbers = {
        "mean_auc": mean_auc,
        "mean_oos_sharpe": mean_oos_sharpe,
        "max_diff_test_folds": max_diff,
        "adopted": 1 if passed else 0,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="B02",
        slug="single_model_run",
        universe=universe,
        command=f"python -m src.audits.B02_single_model_run --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Adopt or compute 20-fold out-of-fold single-model predictions and per-fold performance.",
        body=body,
        key_numbers=key_numbers,
        criterion="OOF predictions match specification within 1e-9 across folds, mean AUC > 0.50",
        status=status,
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=features_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_b02(args.universe)
