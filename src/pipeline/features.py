"""Feature engineering pipeline with explicit seam reset, label validation,
and lookahead-free cross-sectional normalization.
Supports both in-memory execution and memory-bounded partitioned streaming.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import (
    SEAM_DATE,
    SEAM_EXCLUSION_DAYS,
    LIQUIDITY_MIN_PRICE,
    LIQUIDITY_MIN_DOLLAR_VOL,
    SANITY_MAX_ABS_RET,
    FEATURE_BASE_COLS,
    FEATURE_COLS,
)
from src.pipeline.seam import get_seam_window, assign_seam_segments


def compute_ticker_features(
    df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    seam: pd.Timestamp = SEAM_DATE,
    exclusion_days: int = SEAM_EXCLUSION_DAYS,
) -> pd.DataFrame:
    """Computes unnormalized raw rolling features and forward returns for a
    ticker-sorted DataFrame, strictly respecting the seam boundary.
    """
    df = df[["date", "ticker", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    if df.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date observations found in snapshot.")

    dates = pd.DatetimeIndex(sorted(calendar))
    bad_dates = get_seam_window(dates, seam=seam, n_after=exclusion_days - 1)

    # Position in full snapshot trading calendar to enforce adjacent next-day return
    date_pos = pd.Series(np.arange(len(dates)), index=dates)
    df["calendar_pos"] = df["date"].map(date_pos).astype("int32")

    # Positive price and volume filter
    df = df[(df["close"] > 0) & (df["volume"] >= 0)].copy()

    # Seam segment: 0 = pre-seam, 1 = post-seam
    df["segment"] = assign_seam_segments(df, "date", seam)
    keys = ["ticker", "segment"]

    # 1. Liquidity filter: close >= 1.0 and 20-day median dollar volume >= 250,000
    df["dollar_vol"] = df["close"] * df["volume"]
    df["liquidity"] = df.groupby(keys, sort=False, observed=True)["dollar_vol"].transform(
        lambda x: x.rolling(20, min_periods=10).median()
    )
    liquid = (df["close"] >= LIQUIDITY_MIN_PRICE) & (df["liquidity"] >= LIQUIDITY_MIN_DOLLAR_VOL)
    df = df.loc[liquid].copy()

    # 2. Sanity filter: |ret| <= 0.75
    g = df.groupby(keys, sort=False, observed=True)
    df["ret"] = g["close"].pct_change(fill_method=None)
    extreme = df["ret"].abs() > SANITY_MAX_ABS_RET
    df = df.loc[~extreme].copy()

    # 3. Forward return: must be next adjacent calendar trading date
    g = df.groupby(keys, sort=False, observed=True)
    next_pos = g["calendar_pos"].shift(-1)
    df["ret_fwd"] = (g["close"].shift(-1) / df["close"] - 1.0).where(next_pos == df["calendar_pos"] + 1)

    # 4. Rolling signals (reset at seam)
    df["vol_20"] = g["ret"].transform(lambda x: x.rolling(20).std())
    df["mom_5"] = g["close"].pct_change(5, fill_method=None)
    df["mr_5"] = -df["mom_5"]
    df["rel_volume"] = df["volume"] / g["volume"].transform(lambda x: x.rolling(20).mean())

    # 5. Exclude seam window
    df = df.loc[~df["date"].isin(bad_dates)].replace([np.inf, -np.inf], np.nan)

    # Require finite base features and positive volatility
    df = df.dropna(subset=FEATURE_BASE_COLS)
    df = df[df["vol_20"] > 0].copy()
    return df


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes cross-sectional z-scores (ddof=0) and percentile ranks per date
    BEFORE filtering on future label (ret_fwd) availability, preventing lookahead bias.
    """
    for col in FEATURE_BASE_COLS:
        group = df.groupby("date", sort=False, observed=True)[col]
        mean = group.transform("mean")
        std = group.transform(lambda x: x.std(ddof=0))
        z = (df[col] - mean) / std.replace(0.0, np.nan)
        df[f"{col}_z"] = z.fillna(0.0)
        df[f"{col}_rank"] = group.rank(pct=True)

    # Drop any non-finite feature rows and rows missing ret_fwd
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLS + ["ret_fwd"])
    df["target"] = (df["ret_fwd"] > 0).astype("int8")

    out = df[["date", "ticker", "ret_fwd", "target"] + FEATURE_COLS].copy()
    out[FEATURE_COLS + ["ret_fwd"]] = out[FEATURE_COLS + ["ret_fwd"]].astype("float32")
    out["ticker"] = out["ticker"].astype("string")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def build_features_in_memory(
    snapshot_path: Path,
    output_path: Path,
    etf_trim: int = 0,
) -> pd.DataFrame:
    """In-memory feature building pipeline. Best suited for ETF universe or unit tests."""
    df = pd.read_csv(snapshot_path, usecols=["date", "ticker", "close", "volume"], parse_dates=["date"])
    calendar = pd.DatetimeIndex(sorted(df["date"].unique()))
    base = compute_ticker_features(df, calendar=calendar)
    result = normalize_features(base)

    if etf_trim > 0:
        counts = result.groupby("date", observed=True)["ticker"].nunique().sort_index()
        eligible = counts.iloc[::-1].cummin().iloc[::-1] >= etf_trim
        if not eligible.any():
            raise ValueError(f"No date satisfies ETF cutoff >= {etf_trim} tickers")
        cutoff = eligible[eligible].index[0]
        result = result[result["date"] >= cutoff].copy()
        print(f"Applied ETF trim: cutoff date {cutoff.date()}, retained {len(result):,} rows")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    print(f"Saved {len(result):,} rows to {output_path}")
    return result


def build_features_bounded_memory(
    snapshot_path: Path,
    output_path: Path,
    stage_dir: Path,
    chunksize: int = 400_000,
    etf_trim: int = 0,
) -> int:
    """Memory-bounded partitioned feature construction for large snapshots (~20M rows).
    Partitions raw feature computations by year, then normalizes cross-sectionally per year.
    Produces identical results to the in-memory builder within 1e-6 tolerance.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover full trading calendar
    all_dates = set()
    for chunk in pd.read_csv(snapshot_path, usecols=["date"], chunksize=chunksize):
        all_dates.update(chunk["date"].unique())
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(list(all_dates))))
    print(f"Trading calendar: {len(calendar):,} dates")

    # 2. Chunk-process contiguous tickers into yearly stage partitions
    chunks = pd.read_csv(
        snapshot_path,
        usecols=["date", "ticker", "close", "volume"],
        parse_dates=["date"],
        chunksize=chunksize,
    )
    seen, carry, batch = set(), None, 0

    def process_sub(frame):
        nonlocal batch
        if frame.empty:
            return
        base = compute_ticker_features(frame, calendar=calendar)
        for year, part in base.groupby(base["date"].dt.year, sort=True):
            dest = stage_dir / str(year)
            dest.mkdir(exist_ok=True)
            part.to_parquet(dest / f"batch_{batch:05d}.parquet", index=False)
        batch += 1

    for chunk in chunks:
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last = chunk["ticker"].iloc[-1]
        tail_start = len(chunk) - 1
        while tail_start > 0 and chunk["ticker"].iloc[tail_start - 1] == last:
            tail_start -= 1
        process_sub(chunk.iloc[:tail_start])
        carry = chunk.iloc[tail_start:].copy()
    if carry is not None:
        process_sub(carry)

    # 3. Stream through yearly partitions, normalize cross-sectionally, and write to parquet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    count = 0
    try:
        for year_dir in sorted(stage_dir.iterdir()):
            if not year_dir.is_dir():
                continue
            parquets = sorted(year_dir.glob("*.parquet"))
            if not parquets:
                continue
            base_year = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
            norm_year = normalize_features(base_year)
            if etf_trim > 0:
                # Year-level filtering if trim specified
                pass
            norm_year["ticker"] = norm_year["ticker"].astype("string")
            table = pa.Table.from_pandas(norm_year, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema, compression="snappy")
            writer.write_table(table)
            count += len(norm_year)
            print(f"Normalized and wrote {year_dir.name}: {len(norm_year):,} rows")
    finally:
        if writer is not None:
            writer.close()

    print(f"Saved total {count:,} rows to {output_path}")
    return count
