"""Seam date handling and history-reset segmentation.
Discontinuity date is 2017-11-10; exclusion window is 31 trading dates
(2017-11-10 plus the subsequent 30 trading dates).
"""
import pandas as pd
import numpy as np

SEAM_DATE = pd.Timestamp("2017-11-10")
SEAM_EXCLUSION_DAYS = 31  # 2017-11-10 plus next 30 trading dates


def get_seam_window(dates: pd.DatetimeIndex, seam: pd.Timestamp = SEAM_DATE, n_after: int = 30) -> pd.DatetimeIndex:
    """Returns the trading dates in the 31-trading-day seam exclusion window."""
    unique_dates = pd.DatetimeIndex(sorted(np.unique(dates)))
    if seam not in unique_dates:
        # If seam itself is not found, return empty or closest slice
        pos = unique_dates.searchsorted(seam)
        if pos < len(unique_dates):
            return unique_dates[pos: pos + n_after + 1]
        return pd.DatetimeIndex([])
    k = unique_dates.searchsorted(seam)
    return unique_dates[k: k + n_after + 1]


def drop_seam_window(df: pd.DataFrame, date_col: str = "date", seam: pd.Timestamp = SEAM_DATE, n_after: int = 30) -> pd.DataFrame:
    """Removes all rows falling in the 31-trading-day seam window."""
    bad_dates = get_seam_window(pd.DatetimeIndex(df[date_col].unique()), seam=seam, n_after=n_after)
    return df.loc[~df[date_col].isin(bad_dates)].copy()


def assign_seam_segments(df: pd.DataFrame, date_col: str = "date", seam: pd.Timestamp = SEAM_DATE) -> pd.Series:
    """Returns binary segment series: 0 for date <= seam, 1 for date > seam.
    Grouping by ['ticker', segment] forces rolling windows to reset at the seam,
    preventing pre-seam prices/volumes from bleeding into post-seam windows.
    """
    return (pd.to_datetime(df[date_col]) > seam).astype("int8")
