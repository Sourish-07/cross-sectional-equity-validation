"""Compute paired rank-audit diagnostics on public benchmark scores."""

import io
import re
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS


REGIONS = ("Europe", "Japan", "Asia_Pacific_ex_Japan", "North_America")
FIRST_YEAR = 1995
TEST_YEARS = tuple(range(2005, 2025))
LOOKBACK_YEARS = 5
BLOCKS = 8


def first_daily_table(path: Path) -> pd.DataFrame:
    """Read the first daily table in a French Data Library archive."""
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV member: {path}")
        lines = archive.read(members[0]).decode("utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if re.match(r"^\s*\d{8}\s*,", line))
    end = next((i for i in range(start, len(lines)) if not re.match(r"^\s*\d{8}\s*,", lines[i])), len(lines))
    table = pd.read_csv(io.StringIO("\n".join(lines[start - 1:end])), index_col=0)
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m%d")
    table.columns = table.columns.str.strip()
    if not table.index.is_unique or not table.index.is_monotonic_increasing or not table.columns.is_unique:
        raise ValueError(f"Invalid date or series keys: {path}")
    return table.replace([-99.99, -999], np.nan) / 100


def sharpe(returns: pd.DataFrame) -> pd.Series:
    volatility = returns.std(ddof=1)
    if not np.isfinite(returns.to_numpy()).all() or (volatility <= 0).any():
        raise ValueError("Nonfinite returns or zero volatility in an evaluation split")
    return np.sqrt(252) * returns.mean() / volatility


def score_window(train: pd.DataFrame, test: pd.DataFrame, market: pd.Series) -> dict:
    if len(train.index.intersection(test.index)):
        raise ValueError("Training and test windows must be disjoint")
    winner = sharpe(train).idxmax()
    out = sharpe(test)
    equal = sharpe(test.mean(axis=1).to_frame()).iloc[0]
    market_score = sharpe(market.reindex(test.index).to_frame()).iloc[0]
    return {
        "winner": winner,
        "winner_test": float(out[winner]),
        "test_median": float(out.median()),
        "below_pooled_median": bool(out[winner] < out.median()),
        "equal_weight_gain": float(out[winner] - equal),
        "market_gain": float(out[winner] - market_score),
    }


def report_region(portfolios: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    portfolios = portfolios.loc[str(FIRST_YEAR):str(TEST_YEARS[-1])]
    valid = portfolios.dropna()
    aligned = factors.reindex(valid.index)
    available = aligned[["RF", "Mkt-RF"]].notna().all(axis=1)
    common = valid.loc[available]
    excess = common.sub(aligned.loc[available, "RF"], axis=0)
    market = aligned.loc[available, "Mkt-RF"]
    rows = []
    for year in TEST_YEARS:
        train = excess.loc[str(year - LOOKBACK_YEARS):str(year - 1)]
        test = excess.loc[str(year)]
        if len(train) < 1000 or len(test) < 200 or train.index.max() >= test.index.min():
            raise ValueError(f"Incomplete chronological evaluation at {year}")
        rows.append(dict(protocol="walk_forward", split=str(year), **score_window(train, test, market)))
    equal_days = len(excess) // BLOCKS * BLOCKS
    blocks = np.split(np.arange(equal_days), BLOCKS)
    for keep in combinations(range(BLOCKS), BLOCKS // 2):
        held_out = np.isin(np.arange(BLOCKS), keep)
        train = excess.iloc[np.concatenate([block for block, flag in zip(blocks, held_out) if not flag])]
        test = excess.iloc[np.concatenate([block for block, flag in zip(blocks, held_out) if flag])]
        rows.append(dict(protocol="symmetric", split=",".join(map(str, keep)), **score_window(train, test, market)))
    return pd.DataFrame(rows), {
        "input_days": len(portfolios), "portfolio_missing_days": len(portfolios) - len(valid),
        "factor_missing_days": len(valid) - len(common), "aligned_days": len(common),
        "symmetric_tail_days_discarded": len(excess) - equal_days,
    }


def paired_counts(report: pd.DataFrame, gain_column: str) -> dict:
    clear = ~report["below_pooled_median"]
    gain = report[gain_column]
    worse = gain < -1e-12
    return {
        "splits": len(report), "below_median": int((~clear).sum()), "clear": int(clear.sum()),
        "clear_but_loses": int((clear & worse).sum()),
        "fails_but_wins": int((~clear & (gain > 1e-12)).sum()),
        "median_ties": int(report["winner_test"].eq(report["test_median"]).sum()),
        "mean_paired_gain": float(gain.mean()),
        "median_gain_among_clear_losses": float(gain[clear & worse].median()) if (clear & worse).any() else None,
    }


def summarize_tabular(report: pd.DataFrame) -> dict:
    report = report.copy()
    report["total_gain"] = report["winner_test"] - report["default_policy_test"]
    clear = ~report["below_pooled_median"]
    loss = report["total_gain"].lt(-1e-12)
    strict = report["winner_test"].gt(report["test_median"])
    scale = report["default_policy_test"].abs()
    material = loss & scale.gt(0) & (-report["total_gain"]).ge(0.01 * scale)
    counts = paired_counts(report, "total_gain")
    # A single mean difference would combine RMSE, AUC error, and other losses.
    del counts["mean_paired_gain"]
    del counts["median_gain_among_clear_losses"]
    by_dataset = report.assign(clear=clear, clear_but_loses=clear & loss).groupby("dataset")[
        ["clear", "clear_but_loses"]
    ].sum().to_numpy()
    rng = np.random.default_rng(AUDIT_SEED)
    samples = rng.integers(len(by_dataset), size=(BOOTSTRAP_DRAWS, len(by_dataset)))
    draws = by_dataset[samples].sum(axis=1)
    draws = draws[draws[:, 0] > 0]
    interval = np.quantile(draws[:, 1] / draws[:, 0], [0.025, 0.975]).tolist() if len(draws) else None
    return {
        **counts, "datasets": len(by_dataset), "strictly_above_median": int(strict.sum()),
        "strictly_above_median_but_loses": int((strict & loss).sum()),
        "clear_but_loses_by_at_least_one_percent": int((clear & material).sum()),
        "clear_but_loses_fraction_dataset_bootstrap_95": interval,
        "by_problem_type": {
            key: {"clear": int(clear.loc[group.index].sum()),
                  "clear_but_loses": int((clear & loss).loc[group.index].sum())}
            for key, group in report.groupby("problem_type")
        },
    }


def dataset_policy_decisions(report: pd.DataFrame) -> dict:
    """Compare a majority rank rule with mean paired loss within each task."""
    rows = report.assign(
        favorable=report["winner_test"].gt(report["test_median"]),
        gain=report["winner_test"] - report["default_policy_test"],
    )
    grouped = rows.groupby("dataset")[["favorable", "gain"]].mean()
    clear = grouped["favorable"].gt(0.5)
    return {
        "datasets": len(grouped),
        "majority_strict_rank_clear": int(clear.sum()),
        "majority_clear_but_mean_loss": int((clear & grouped["gain"].lt(-1e-12)).sum()),
        "no_majority_but_mean_gain": int((~clear & grouped["gain"].gt(1e-12)).sum()),
    }
