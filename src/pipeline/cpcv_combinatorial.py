"""Combinatorial Purged Cross-Validation (CPCV) with row-balanced blocks and embargo.
Partitions dates into N blocks and generates all C(N, k) combinations of test blocks.
"""
from math import comb
from itertools import combinations
from typing import Generator, Tuple, List
import numpy as np
import pandas as pd

from src.config import EMBARGO_DAYS


def _row_balanced_blocks(dates: pd.Series, n_blocks: int = 10) -> List[np.ndarray]:
    """Partitions unique dates into n_blocks row-balanced blocks."""
    dates = pd.to_datetime(dates)
    date_counts = dates.value_counts().sort_index()
    cum_rows = date_counts.cumsum()
    total_rows = cum_rows.iloc[-1]
    boundaries = np.linspace(0, total_rows, n_blocks + 1)
    unique_dates = date_counts.index.values
    block_edges = np.searchsorted(cum_rows.values, boundaries[1:-1])
    return np.split(unique_dates, block_edges)


def get_combinatorial_cpcv_splits(
    dates: pd.Series,
    n_blocks: int = 10,
    k_test_blocks: int = 2,
    embargo_days: int = EMBARGO_DAYS,
) -> Generator[Tuple[np.ndarray, np.ndarray, int], None, None]:
    """Yields (train_idx, test_idx, combo_id) for every C(n_blocks, k_test_blocks) split.
    Default: n_blocks=10, k_test_blocks=2 -> C(10,2) = 45 combinations.
    """
    dates = pd.to_datetime(dates)
    blocks = _row_balanced_blocks(dates, n_blocks)
    embargo = pd.Timedelta(days=embargo_days)

    for combo_id, test_block_idxs in enumerate(combinations(range(n_blocks), k_test_blocks)):
        test_dates = np.concatenate([blocks[i] for i in test_block_idxs])
        test_mask = dates.isin(test_dates)

        embargo_mask = pd.Series(False, index=dates.index)
        for i in test_block_idxs:
            min_d, max_d = blocks[i].min(), blocks[i].max()
            embargo_mask |= (dates >= min_d - embargo) & (dates <= max_d + embargo)

        train_mask = ~test_mask & ~embargo_mask
        yield np.where(train_mask)[0], np.where(test_mask)[0], combo_id


def count_combinations(n_blocks: int = 10, k_test_blocks: int = 2) -> int:
    """Returns number of CPCV combinations C(n_blocks, k_test_blocks)."""
    return comb(n_blocks, k_test_blocks)

