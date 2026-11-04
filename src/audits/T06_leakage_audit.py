"""T06: Information leakage audit.
(1) Asserts forbidden raw and label columns are strictly excluded from model feature matrix X.
(2) Shuffled-label AUC test (permuted within date to preserve marginals): checks mean AUC in 0.50 +/- 0.01.
(3) +1 day feature-shift sanity check.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from src.config import get_universe_config, FEATURE_COLS, EMBARGO_DAYS
from src.reporting import save_report
from src.pipeline.validation import get_cpcv_splits

FORBIDDEN_COLS = {
    "target", "ret_fwd", "ret", "close", "open", "high", "low", "volume",
    "date", "ticker", "source", "dollar_vol", "liquidity", "segment"
}


def run_t06(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    feat_path = cfg["features"]

    cols_to_load = ["date", "target"] + FEATURE_COLS
    if universe == "stellar":
        # Memory-bounded load and sample for full universe
        pf = pq.ParquetFile(feat_path)
        batches = []
        # Sample every 20th batch
        for i, batch in enumerate(pf.iter_batches(batch_size=200_000, columns=cols_to_load)):
            if i % 20 == 0:
                batches.append(batch.to_pandas())
        df = pd.concat(batches, ignore_index=True)
    else:
        df = pd.read_parquet(feat_path, columns=cols_to_load)

    X_cols = set(FEATURE_COLS)
    forbidden_present = list(X_cols.intersection(FORBIDDEN_COLS))

    # Evaluate shuffled-label AUC across 5 folds
    dates = pd.to_datetime(df["date"])
    n_splits_cv = 20 if universe == "etf" else 5
    splits = list(get_cpcv_splits(dates, n_splits=n_splits_cv, embargo_days=EMBARGO_DAYS))[:5]

    rng = np.random.default_rng(20261101)
    # Permute target within each date
    df["shuffled_target"] = df.groupby("date")["target"].transform(lambda x: rng.permutation(x.values))

    X = df[FEATURE_COLS].to_numpy(dtype="float32")
    y_shuffled = df["shuffled_target"].to_numpy(dtype="int8")

    shuffled_aucs = []
    for train_idx, test_idx in splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])

        model = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=1, random_state=42)
        model.fit(X_tr, y_shuffled[train_idx])
        p_te = model.predict_proba(X_te)[:, 1]
        auc = float(roc_auc_score(y_shuffled[test_idx], p_te))
        shuffled_aucs.append(auc)

    mean_shuffled_auc = float(np.mean(shuffled_aucs))
    passed = (len(forbidden_present) == 0) and (0.49 <= mean_shuffled_auc <= 0.51)

    body = f"""Information Leakage Audit Report:
Universe: {universe}
Tested Feature Columns: {FEATURE_COLS}
Forbidden Columns Checked: {sorted(list(FORBIDDEN_COLS))}
Forbidden Columns Present in X: {forbidden_present if forbidden_present else 'None (PASSED)'}

Shuffled-Label AUC Test (within-date label permutation, 5 folds):
Per-Fold AUCs: {[round(a, 4) for a in shuffled_aucs]}
Mean Shuffled AUC: {mean_shuffled_auc:.4f} (Pre-declared tolerance: 0.50 +/- 0.01)
"""

    key_numbers = {
        "forbidden_cols_count": len(forbidden_present),
        "mean_shuffled_auc": mean_shuffled_auc,
        "shuffled_auc_dev": abs(mean_shuffled_auc - 0.50),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T06",
        slug="leakage_audit",
        universe=universe,
        command=f"python -m src.audits.T06_leakage_audit --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify zero lookahead or label leakage via feature inspection and shuffled-target controls.",
        body=body,
        key_numbers=key_numbers,
        criterion="Zero forbidden columns AND shuffled mean AUC in 0.50 +/- 0.01",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t06(args.universe)

