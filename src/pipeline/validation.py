"""Purged K-Fold Cross-Validation with calendar embargo and row-balanced folds.
Ensures folds have comparable sample sizes despite cross-sectional universe growth.
"""
from typing import Generator, Tuple
import numpy as np
import pandas as pd

from src.config import EMBARGO_DAYS


def get_cpcv_splits(
    dates: pd.Series,
    n_splits: int = 20,
    embargo_days: int = EMBARGO_DAYS,
) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """Yields (train_idx, test_idx) for 20 row-balanced purged K-folds.
    - Dates are grouped and partitioned into n_splits folds balanced by row counts.
    - An embargo of embargo_days (calendar days) is enforced on both sides of test dates.
    - Returns integer indices into the input dates series.
    """
    dates = pd.to_datetime(dates)
    date_counts = dates.value_counts().sort_index()
    cum_rows = date_counts.cumsum()
    total_rows = cum_rows.iloc[-1]
    boundaries = np.linspace(0, total_rows, n_splits + 1)

    unique_dates = date_counts.index.values
    fold_edges = np.searchsorted(cum_rows.values, boundaries[1:-1])
    folds = np.split(unique_dates, fold_edges)

    embargo = pd.Timedelta(days=embargo_days)

    for i in range(n_splits):
        test_dates = folds[i]
        min_d, max_d = test_dates.min(), test_dates.max()

        test_mask = dates.isin(test_dates)
        embargo_mask = (dates >= min_d - embargo) & (dates <= max_d + embargo)

        train_mask = ~test_mask & ~embargo_mask

        yield np.where(train_mask)[0], np.where(test_mask)[0]

