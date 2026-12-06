"""Replicate the selection audit on three consecutive M4 forecast horizons."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from sklearn.metrics import roc_auc_score

from src.multitrial.selection_audit import AUDIT_SEED, audit_selection, summarize_audit


M4_PERIODS = {"Yearly": (6, 1), "Quarterly": (8, 4), "Monthly": (18, 12),
              "Weekly": (13, 1), "Daily": (14, 1), "Hourly": (48, 24)}


def mean_forecast(history, horizon, window):
    return np.full(horizon, np.mean(history[-window:]))


def smooth_forecast(history, horizon, alpha):
    levels, _ = lfilter([alpha], [1, -(1 - alpha)], history, zi=[(1 - alpha) * history[0]])
    return np.full(horizon, levels[-1])


def trend_forecast(history, horizon, window):
    recent = history[-window:]
    time = np.arange(len(recent), dtype=float)
    centered = time - time.mean()
    slope = np.dot(centered, recent - recent.mean()) / np.dot(centered, centered)
    end = recent.mean() + slope * (time[-1] - time.mean())
    return end + slope * np.cumsum(0.9 ** np.arange(1, horizon + 1))


def autoregressive_forecast(history, horizon, lag_count):
    center = history.mean()
    windows = np.lib.stride_tricks.sliding_window_view(history - center, lag_count + 1)
    design, target = windows[:, :-1], windows[:, -1]
    gram = design.T @ design
    penalty = max(np.trace(gram) / lag_count, 1e-12)
    beta = np.linalg.solve(gram + penalty * np.eye(lag_count), design.T @ target)
    lagged = (history[-lag_count:] - center).tolist()
    forecast = []
    for _ in range(horizon):
        value = float(np.dot(beta, lagged[-lag_count:]))
        forecast.append(center + value)
        lagged.append(value)
    return np.array(forecast)


GRIDS = {
    "moving_mean": (mean_forecast, (1, 2, 4, 8, 16, 32)),
    "smoothing": (smooth_forecast, (0.2, 0.05, 0.1, 0.4, 0.6, 0.9)),
    "damped_trend": (trend_forecast, (16, 4, 8, 24, 32, 64)),
    "ridge_ar": (autoregressive_forecast, (3, 1, 2, 4, 6, 8)),
}


def score_series(history, final, horizon, period):
    """Select on one historical horizon, diagnose on the next, evaluate on M4 test."""
    origin_data = [
        (history[:-2 * horizon], history[-2 * horizon:-horizon]),
        (history[:-horizon], history[-horizon:]),
        (history, final),
    ]
    scales = [np.abs(past[period:] - past[:-period]).mean() for past, _ in origin_data]
    if min(scales) <= 0:
        return []
    results = []
    for family, (forecast, grid) in GRIDS.items():
        for index, setting in enumerate(grid):
            losses = [
                np.abs(forecast(past, horizon, setting) - actual).mean() / scale
                for (past, actual), scale in zip(origin_data, scales)
            ]
            results.append({
                "family": family, "candidate": f"{family}_{index}", "default": index == 0,
                "validation": -losses[0], "diagnostic": -losses[1], "test": -losses[2],
            })
    return results


def run_m4_replication(
    input_dir: Path, output: Path, *, series_per_frequency: int = 100, exclude_series: tuple[Path, ...] = (),
    require_full_sample: bool = False,
) -> None:
    if series_per_frequency < 1:
        raise ValueError("series_per_frequency must be positive")
    excluded = set()
    for sample_path in exclude_series:
        excluded.update(pd.read_csv(sample_path, usecols=["dataset"])["dataset"])
    rng = np.random.default_rng(AUDIT_SEED)
    rows, coverage, sample = [], {}, []
    for frequency, (horizon, period) in M4_PERIODS.items():
        train_path = input_dir / f"{frequency}-train.csv"
        test_path = input_dir / f"{frequency}-test.csv"
        train = pd.read_csv(train_path, index_col=0).sort_index()
        test = pd.read_csv(test_path, index_col=0).sort_index()
        if not (train.index.is_unique and train.index.equals(test.index) and test.shape[1] == horizon):
            raise ValueError(f"M4 train/test schema mismatch for {frequency}")
        minimum = 2 * horizon + max(17, period + 1)
        eligible = train.index[train.notna().sum(axis=1).ge(minimum) & ~train.index.isin(excluded)]
        sampled = sorted(rng.choice(eligible.to_numpy(), min(len(eligible), series_per_frequency), replace=False))
        scored_count = 0
        for series in sampled:
            history = train.loc[series].dropna().to_numpy(dtype=float)
            final = test.loc[series].to_numpy(dtype=float)
            if not (np.isfinite(history).all() and np.isfinite(final).all()):
                raise ValueError(f"Nonfinite M4 observations for {series}")
            series_scores = score_series(history, final, horizon, period)
            scored_count += bool(series_scores)
            sample.append({"dataset": series, "frequency": frequency, "scored": bool(series_scores)})
            rows.extend(dict(row, dataset=series, split=0, frequency=frequency) for row in series_scores)
        if require_full_sample and scored_count != series_per_frequency:
            raise ValueError(f"Expected {series_per_frequency} scorable M4 series for {frequency}; got {scored_count}")
        hashes = {}
        for path in (train_path, test_path):
            with path.open("rb") as stream:
                hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        coverage[frequency] = {"eligible": len(eligible), "sampled": len(sampled), "scored": scored_count, "sha256": hashes}

    scores = pd.DataFrame(rows)
    final_report = audit_selection(scores)
    early_report = audit_selection(scores.drop(columns="test").rename(columns={"diagnostic": "test"}))
    rank_columns = ["pooled_loss_rank", "balanced_loss_rank", "matched_loss_rank",
                    "min_family_loss_rank", "max_family_loss_rank", "test_median", "below_pooled_median",
                    "double_family_weights_can_flip_rank"]
    final_report = final_report.merge(scores[["dataset", "frequency"]].drop_duplicates(),
                                      on="dataset", validate="one_to_one")
    prospective = final_report.drop(columns=rank_columns).merge(
        early_report[["dataset", "candidate", "tuning_gain", *rank_columns]].rename(
            columns={"test_median": "diagnostic_median", "tuning_gain": "diagnostic_tuning_gain"}
        ), on=["dataset", "candidate"], validate="one_to_one"
    )
    if len(prospective) != len(final_report):
        raise AssertionError("Forecast evaluation unexpectedly changed the validation-selected winner")
    output.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output / "scores.parquet", index=False)
    pd.DataFrame(sample).to_csv(output / "sample.csv", index=False)
    final_report.to_csv(output / "same_horizon_splits.csv", index=False)
    prospective.to_csv(output / "next_horizon_splits.csv", index=False)
    summary = {"coverage": coverage}
    for name, report in [("same_horizon", final_report), ("next_horizon", prospective)]:
        summary[name] = summarize_audit(report)
        summary[f"{name}_by_frequency"] = {
            str(freq): summarize_audit(group) for freq, group in report.groupby("frequency")
        }
    summary["next_horizon"]["diagnostic_gain_auroc"] = float(roc_auc_score(
        prospective["positive_tuning_gain"], prospective["diagnostic_tuning_gain"]
    )) if prospective["positive_tuning_gain"].nunique() == 2 else None
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--series-per-frequency", type=int, default=100)
    parser.add_argument("--exclude-series", type=Path, action="append", default=[],
                        help="Earlier sample CSV whose series must be left out. Repeat to exclude multiple samples.")
    args = parser.parse_args()
    if args.series_per_frequency < 1:
        parser.error("--series-per-frequency must be positive")
    run_m4_replication(args.input, args.output, series_per_frequency=args.series_per_frequency,
                       exclude_series=tuple(args.exclude_series))
    print(f"Wrote {len(final_report)} M4 series to {args.output}")


if __name__ == "__main__":
    main()
