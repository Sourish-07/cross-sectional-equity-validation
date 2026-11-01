"""T40: Portfolio turnover unit test and baseline model turnover evaluation.
(1) Runs toy panel unit test with exact known entries, exits, and date gaps: asserts [1.0, 0.8, 0.3].
(2) Compares corrected compute_turnover vs legacy naive turnover_diff_only on full sample.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report
from src.pipeline.portfolio import build_weights, compute_turnover, turnover_diff_only


def run_t40(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    preds_path = cfg["predictions"]
    feat_path = cfg["features"]

    # 1. Toy Panel Unit Test
    df_toy = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-03"]),
        "ticker": ["A", "B", "A", "A", "B"],
        "w": [0.5, -0.5, 0.2, 0.4, -0.1],
    })
    toy_turnover = compute_turnover(df_toy).to_numpy()
    expected_toy = np.array([1.0, 0.8, 0.3])
    toy_passed = bool(np.allclose(toy_turnover, expected_toy, atol=1e-10))

    # 2. Real Data Comparison
    df_pred = pd.read_parquet(preds_path)
    df_feat = pd.read_parquet(feat_path, columns=["date", "ticker"])
    df = pd.merge(df_pred, df_feat, on=["date", "ticker"]).sort_values("date").reset_index(drop=True)
    df["w"] = build_weights(df)

    t_corrected = compute_turnover(df)
    t_diff = turnover_diff_only(df)

    mean_corr = float(t_corrected.mean())
    med_corr = float(t_corrected.median())
    p95_corr = float(t_corrected.quantile(0.95))

    mean_diff = float(t_diff.mean())
    med_diff = float(t_diff.median())
    p95_diff = float(t_diff.quantile(0.95))

    body = f"""Portfolio Turnover Implementation & Calibration Audit:
Universe: {universe} ({len(df):,} positions across {len(t_corrected):,} dates)

1. Analytical Toy Panel Verification:
- Known True Turnover: [1.0, 0.8, 0.3]
- Computed Turnover:   {[round(x, 4) for x in toy_turnover.tolist()]}
- Toy Panel Unit Test Status: {'PASS' if toy_passed else 'FAIL'}

2. Full-Sample Daily Turnover Comparison:
Metric                  | Corrected (Entries/Exits/Gaps) | Legacy Naive (diff only) | Underestimation Ratio
-------------------------------------------------------------------------------------------------
Mean Daily Turnover     | {mean_corr:.4f}                         | {mean_diff:.4f}                  | {mean_corr / (mean_diff + 1e-9):.2f}x
Median Daily Turnover   | {med_corr:.4f}                         | {med_diff:.4f}                  | {med_corr / (med_diff + 1e-9):.2f}x
95th Percentile Turnover| {p95_corr:.4f}                         | {p95_diff:.4f}                  | {p95_corr / (p95_diff + 1e-9):.2f}x
"""

    key_numbers = {
        "toy_panel_passed": 1 if toy_passed else 0,
        "mean_turnover_corrected": mean_corr,
        "mean_turnover_diff_only": mean_diff,
        "turnover_underestimation_ratio": (mean_corr / (mean_diff + 1e-9)),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T40",
        slug="turnover",
        universe=universe,
        command=f"python -m src.costs.T40_turnover --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify turnover accounting for entry/exit boundaries and compare against naive diff.",
        body=body,
        key_numbers=key_numbers,
        criterion="Toy panel matches [1.0, 0.8, 0.3] exactly within 1e-10",
        status="PASS" if toy_passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t40(args.universe)
