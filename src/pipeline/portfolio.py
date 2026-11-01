"""Portfolio construction, return computation, Sharpe ratio calculation,
and transaction cost / turnover models.
"""
from typing import Optional
import numpy as np
import pandas as pd

from src.config import MAX_WEIGHT, TRADING_DAYS_PER_YEAR


def build_weights(
    df: pd.DataFrame,
    pred_col: str = "pred",
    max_weight: float = MAX_WEIGHT,
) -> pd.Series:
    """Dollar-neutral, leverage-normalized cross-sectional portfolio weights.
    - Demeans predictions cross-sectionally per date: w_raw = pred - mean(pred)
    - Normalizes by gross exposure: denom = sum(|w_raw|) + 1e-12
    - Clips weights to [-max_weight, max_weight]
    """
    demeaned = df.groupby("date")[pred_col].transform(lambda x: x - x.mean())
    denom = df.groupby("date")[pred_col].transform(lambda x: (x - x.mean()).abs().sum() + 1e-12)
    weights = (demeaned / denom).clip(-max_weight, max_weight)
    return weights


def compute_turnover(
    df: pd.DataFrame,
    date_col: str = "date",
    ticker_col: str = "ticker",
    weight_col: str = "w",
) -> pd.Series:
    """Turnover with explicit position entries, exits, and missing-date gaps.
    Counts entries (0 -> w), full exits (w -> 0 when ticker drops out of universe),
    and calendar gaps without the one-half factor, matching Codex's convention.
    Verified on the T40 toy panel: returns exact daily turnover [1.0, 0.8, 0.3].
    """
    x = df[[date_col, ticker_col, weight_col]].copy()
    if x.duplicated([date_col, ticker_col]).any():
        raise ValueError("Duplicate date/ticker observations in portfolio weights")
    calendar = pd.Index(sorted(x[date_col].unique()))
    day_map = pd.Series(np.arange(len(calendar)), index=calendar)
    x["_day"] = x[date_col].map(day_map).astype("int32")
    x = x.sort_values([ticker_col, "_day"])

    group = x.groupby(ticker_col, observed=True, sort=False)
    previous_day = group["_day"].shift()
    previous_weight = group[weight_col].shift().fillna(0.0)
    next_day = group["_day"].shift(-1)

    # Adjacent consecutive trading dates vs date gaps
    adjacent = (x["_day"] - previous_day) == 1
    entry_and_change = np.where(
        adjacent,
        np.abs(x[weight_col] - previous_weight),
        np.abs(x[weight_col]),
    )
    daily = np.bincount(x["_day"], weights=entry_and_change, minlength=len(calendar))

    # Ticker exits: positions that are not present on next day
    exited = ((next_day - x["_day"]) != 1) & (x["_day"] < len(calendar) - 1)
    daily += np.bincount(
        x.loc[exited, "_day"] + 1,
        weights=np.abs(x.loc[exited, weight_col]),
        minlength=len(calendar),
    )
    return pd.Series(daily, index=calendar, name="turnover")


def turnover_diff_only(
    df: pd.DataFrame,
    date_col: str = "date",
    ticker_col: str = "ticker",
    weight_col: str = "w",
) -> pd.Series:
    """Naive legacy turnover using groupby('ticker').diff().
    Under-reports turnover by ignoring new position entries, full position exits,
    and missing date gaps. Retained for direct comparison in T40.
    """
    sorted_df = df.sort_values([ticker_col, date_col])
    diffs = sorted_df.groupby(ticker_col)[weight_col].diff().abs()
    return diffs.groupby(sorted_df[date_col]).sum().fillna(0.0)


def compute_daily_returns(
    df: pd.DataFrame,
    weight_col: str = "w",
    ret_col: str = "ret_fwd",
    cost_per_turnover: float = 0.0,
    turnover: Optional[pd.Series] = None,
) -> pd.Series:
    """Computes daily gross and net portfolio returns."""
    gross = df.groupby("date").apply(
        lambda x: np.sum(x[weight_col] * x[ret_col]), include_groups=False
    ).sort_index()

    if cost_per_turnover > 0.0:
        if turnover is None:
            turnover = compute_turnover(df, weight_col=weight_col)
        # Reindex turnover to match return dates
        t_aligned = turnover.reindex(gross.index).fillna(0.0)
        gross = gross - cost_per_turnover * t_aligned
    return gross


def sharpe(
    daily_returns: pd.Series,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sharpe ratio: sqrt(252) * mean(R) / std(R, ddof=1)."""
    x = daily_returns.dropna()
    if len(x) < 5 or x.std(ddof=1) == 0:
        return np.nan
    return float(np.sqrt(trading_days) * x.mean() / x.std(ddof=1))


def stream_portfolio_sharpe(
    dates: np.ndarray,
    predictions: np.ndarray,
    returns: np.ndarray,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """High-performance, bounded-memory NumPy portfolio Sharpe calculation.
    Mathematically identical to build_weights + compute_daily_returns + sharpe.
    """
    dates = np.asarray(dates)
    predictions = np.asarray(predictions, dtype="float64")
    returns = np.asarray(returns, dtype="float64")

    if len(dates) != len(predictions) or len(dates) != len(returns):
        raise ValueError("Dates, predictions, and returns must have identical lengths")

    _, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
    totals = np.bincount(inverse, weights=predictions)
    centered = predictions - totals[inverse] / counts[inverse]
    denom = np.bincount(inverse, weights=np.abs(centered))
    weights = np.clip(centered / (denom[inverse] + 1e-12), -MAX_WEIGHT, MAX_WEIGHT)
    gross = np.bincount(inverse, weights=weights * returns)

    if len(gross) < 5 or gross.std(ddof=1) == 0:
        return np.nan
    return float(np.sqrt(trading_days) * gross.mean() / gross.std(ddof=1))
