"""T10: Fold-score summary ("Single-Model PBO").
Reports 20-row fold table (n_days, IS Sharpe, OOS Sharpe, AUC),
mean IS/OOS, observed fold score, and corr(IS, OOS).
"""
import sys
import argparse
import datetime
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import get_universe_config, EMBARGO_DAYS, ANN_FACTOR
from src.reporting import save_report
from src.pipeline.validation import get_cpcv_splits
from src.pipeline.portfolio import build_weights, compute_daily_returns, sharpe


def compute_fold_score(is_scores: np.ndarray, oos_scores: np.ndarray) -> Tuple[float, float]:
    """Computes fold-based complement overfitting score and IS/OOS correlation.
    Rank folds by IS performance; measure fraction of top-half IS folds
    whose OOS score lands below the OOS median.
    """
    K = len(is_scores)
    ranks = (-is_scores).argsort().argsort() + 1  # 1 = best
    top = ranks <= (K / 2)
    median_oos = np.nanmedian(oos_scores)
    fold_score = float(np.nanmean(oos_scores[top] < median_oos))
    corr = float(np.corrcoef(is_scores, oos_scores)[0, 1])
    return fold_score, corr


def run_t10(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    preds_path = cfg["predictions"]
    feat_path = cfg["features"]

    df_pred = pd.read_parquet(preds_path)
    df_feat = pd.read_parquet(feat_path, columns=["date", "ticker", "ret_fwd", "target"])
    if len(df_pred) == len(df_feat) and (df_pred["date"].values == df_feat["date"].values).all() and (df_pred["ticker"].values == df_feat["ticker"].values).all():
        df = df_pred
        df["ret_fwd"] = df_feat["ret_fwd"].values
        df["target"] = df_feat["target"].values
    else:
        df = pd.merge(df_pred, df_feat, on=["date", "ticker"])
    if not df["date"].is_monotonic_increasing:
        df = df.sort_values("date").reset_index(drop=True)

    df["w"] = build_weights(df)
    daily = compute_daily_returns(df).dropna()
    dates = daily.index
    pos_map = pd.Series(np.arange(len(dates)), index=dates)
    r = daily.values.astype("float64")
    df.drop(columns=["w"], inplace=True)
    import gc
    gc.collect()

    ANN = np.sqrt(252)

    fold_rows = []
    is_sharpes = []
    oos_sharpes = []

    embargo = pd.Timedelta(days=EMBARGO_DAYS)

    for fold_id, (tr_idx, te_idx) in enumerate(get_cpcv_splits(df["date"], n_splits=20, embargo_days=EMBARGO_DAYS), 1):
        te_dates = pd.Index(df["date"].iloc[te_idx].unique()).intersection(dates)
        min_te = te_dates.min()
        max_te = te_dates.max()

        m_te = (dates >= min_te) & (dates <= max_te)
        m_tr = (dates < min_te - embargo) | (dates > max_te + embargo)

        r_tr = r[m_tr]
        r_te = r[m_te]

        is_sh = float(ANN * r_tr.mean() / (r_tr.std(ddof=1) + 1e-12))
        oos_sh = float(ANN * r_te.mean() / (r_te.std(ddof=1) + 1e-12))

        # AUC on test set
        p_te = df["pred"].iloc[te_idx].values
        y_te = df["target"].iloc[te_idx].values
        auc = float(roc_auc_score(y_te, p_te))
        del tr_idx, te_idx, p_te, y_te

        is_sharpes.append(is_sh)
        oos_sharpes.append(oos_sh)

        fold_rows.append({
            "fold": fold_id,
            "train_days": len(r_tr),
            "test_days": len(r_te),
            "auc": auc,
            "is_sharpe": is_sh,
            "oos_sharpe": oos_sh,
        })

    is_arr = np.array(is_sharpes)
    oos_arr = np.array(oos_sharpes)
    score, corr = compute_fold_score(is_arr, oos_arr)

    df_table = pd.DataFrame(fold_rows)

    body = f"""Fold-Based Score Summary ("Single-Model PBO"):
Universe: {universe} (20 row-balanced folds, 35-day embargo)

20-Fold Performance Table:
{df_table.to_string(index=False)}

Summary Statistics:
Mean IS Sharpe: {is_arr.mean():.4f} (std: {is_arr.std():.4f})
Mean OOS Sharpe: {oos_arr.mean():.4f} (std: {oos_arr.std():.4f})
Mean Fold AUC: {df_table['auc'].mean():.4f}

Observed Fold-Complement Score: {score:.4f}
Correlation between IS and OOS Sharpe: {corr:.4f}
"""

    key_numbers = {
        "fold_score": score,
        "corr_is_oos": corr,
        "mean_is_sharpe": float(is_arr.mean()),
        "mean_oos_sharpe": float(oos_arr.mean()),
        "mean_auc": float(df_table["auc"].mean()),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T10",
        slug="fold_score_summary",
        universe=universe,
        command=f"python -m src.foldscore.T10_fold_score_summary --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Report 20-fold out-of-fold single-model performance, complement fold score, and IS/OOS correlation.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document 20-fold metrics, fold score, and correlation (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t10(args.universe)
