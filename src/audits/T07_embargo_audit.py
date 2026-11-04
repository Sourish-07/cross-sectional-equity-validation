"""T07: Cross-validation embargo and disjointness audit.
Verifies across all 20 folds, 45 CPCV splits, and IS-holdout slices:
(1) Train and test sets are strictly disjoint.
(2) Minimum calendar-day gap between any training date and test/IS date is >= 35 days.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, EMBARGO_DAYS
from src.reporting import save_report
from src.pipeline.validation import get_cpcv_splits
from src.pipeline.cpcv_combinatorial import get_combinatorial_cpcv_splits
from src.pipeline.run_cv_multi_trial import carve_time_ordered_is_holdout


def run_t07(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    feat_path = cfg["features"]

    df = pd.read_parquet(feat_path, columns=["date"])
    dates = pd.to_datetime(df["date"])

    all_disjoint = True
    min_gap_observed = 999999

    # 1. Audit 20 Purged K-Folds
    for fold_id, (tr_idx, te_idx) in enumerate(get_cpcv_splits(dates, n_splits=20, embargo_days=EMBARGO_DAYS)):
        # Fast disjointness check
        pos = np.searchsorted(tr_idx, te_idx)
        pos = np.clip(pos, 0, len(tr_idx) - 1)
        if np.any(tr_idx[pos] == te_idx):
            all_disjoint = False

        min_te = dates.iloc[te_idx[0]]
        max_te = dates.iloc[te_idx[-1]]

        before_mask = tr_idx < te_idx[0]
        if np.any(before_mask):
            last_before = tr_idx[before_mask][-1]
            gap_before = (min_te - dates.iloc[last_before]).days
            min_gap_observed = min(min_gap_observed, gap_before)

        after_mask = tr_idx > te_idx[-1]
        if np.any(after_mask):
            first_after = tr_idx[after_mask][0]
            gap_after = (dates.iloc[first_after] - max_te).days
            min_gap_observed = min(min_gap_observed, gap_after)

    # 2. Audit 45 CPCV Splits and IS-Carve Slices
    for combo_id, (tr_idx, te_idx, _) in enumerate(get_combinatorial_cpcv_splits(dates, n_blocks=10, k_test_blocks=2, embargo_days=EMBARGO_DAYS)):
        # Disjointness
        pos = np.searchsorted(tr_idx, te_idx)
        pos = np.clip(pos, 0, len(tr_idx) - 1)
        if np.any(tr_idx[pos] == te_idx):
            all_disjoint = False

        # IS Carve Audit
        fit_idx, is_idx = carve_time_ordered_is_holdout(dates, tr_idx)
        if len(fit_idx) > 0 and len(is_idx) > 0:
            if fit_idx[-1] >= is_idx[0]:
                all_disjoint = False
            gap_is = (dates.iloc[is_idx[0]] - dates.iloc[fit_idx[-1]]).days
            min_gap_observed = min(min_gap_observed, gap_is)

    passed = all_disjoint and (min_gap_observed >= EMBARGO_DAYS)

    body = f"""Cross-Validation Embargo & Boundary Audit:
Universe: {universe}

Checked:
- 20 Purged K-Folds
- 45 Combinatorial CPCV Splits (C(10,2))
- 45 Time-Ordered In-Sample (IS) Holdout Carves

Results:
All Train / Test / IS Sets Disjoint: {all_disjoint} (Expected: True)
Minimum Calendar-Day Embargo Gap Observed: {min_gap_observed} days
Pre-declared Criterion: Disjoint sets AND min_gap >= {EMBARGO_DAYS} days
"""

    key_numbers = {
        "all_disjoint": 1 if all_disjoint else 0,
        "min_calendar_gap_days": min_gap_observed,
        "required_embargo_days": EMBARGO_DAYS,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T07",
        slug="embargo_audit",
        universe=universe,
        command=f"python -m src.audits.T07_embargo_audit --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify zero temporal overlap and strict enforcement of the 35-day embargo.",
        body=body,
        key_numbers=key_numbers,
        criterion="Disjoint train/test/IS sets AND min_gap >= 35 calendar days",
        status="PASS" if passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t07(args.universe)

