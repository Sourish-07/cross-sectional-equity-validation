"""Build historical market diagnostics from saved fold reports and grids."""

import argparse
from io import StringIO
from pathlib import Path
import re

import matplotlib
import numpy as np
import pandas as pd

from src.multitrial.T22_multitrial_pbo import calculate_pbo_stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "reproduction" / "legacy"
TRIAL_COUNTS = (7, 15, 30)


def read_report_table(report: Path, heading: str, rows: int, key: str, start: int) -> pd.DataFrame:
    section = report.read_text(encoding="utf-8").split(heading, maxsplit=1)[1]
    table = section.strip().split("\n\n", maxsplit=1)[0]
    frame = pd.read_csv(StringIO(table), sep=r"\s+")
    if frame[key].tolist() != list(range(start, start + rows)):
        raise ValueError(f"Incomplete table in {report.name}")
    return frame


def read_null_summary(report_dir: Path) -> tuple[float, pd.DataFrame]:
    method_names = ["Date permutation", "Circular shift", "Stationary bootstrap"]
    permutation = (report_dir / "T12_fold_null_permutation.txt").read_text(encoding="utf-8")
    dependence = (report_dir / "T13_fold_null_dependence_preserving.txt").read_text(encoding="utf-8")
    observed = [
        float(re.search(r"^observed_fold_score = ([\d.]+)$", text, re.MULTILINE)[1])
        for text in (permutation, dependence)
    ]
    quantiles = re.findall(r"Quantiles: p05=([\d.]+), p50=([\d.]+), p95=([\d.]+)", permutation + dependence)
    if len(quantiles) != len(method_names) or observed[0] != observed[1]:
        raise ValueError(f"Inconsistent null reports in {report_dir}")
    frame = pd.DataFrame(quantiles, columns=["p05", "p50", "p95"]).astype(float)
    frame.insert(0, "method", method_names)
    frame["observed_fold_score"] = observed[0]
    return observed[0], frame


def build_universe(universe: str, output: Path) -> None:
    reports = LEGACY / ("stellar" if universe == "stellar" else "stellar_etf")
    grids = ROOT / "data" / universe / "processed"
    folds = read_report_table(reports / "T10_fold_score_summary.txt", "20-Fold Performance Table:", 20, "fold", 1)
    blocks = read_report_table(reports / "T31_block_diagnostics.txt", "Block Table:", 10, "block_id", 0)
    observed, nulls = read_null_summary(reports)
    grid_rows = []
    pbo_report = (reports / "T22_multitrial_pbo.txt").read_text(encoding="utf-8")
    for n in TRIAL_COUNTS:
        result = calculate_pbo_stats(grids / f"multi_trial_summaries_n{n}", n)
        recorded = float(re.search(rf"^pbo_n{n} = ([\d.]+)$", pbo_report, re.MULTILINE)[1])
        if result["n_splits"] != 45:
            raise ValueError(f"Saved {universe} N={n} grid must contain 45 splits")
        agrees = bool(np.isclose(result["pbo"], recorded, atol=5e-7, rtol=0))
        if not agrees:
            print(f"{universe} N={n}: archived report {recorded:.6f}, saved grid {result['pbo']:.6f}")
        below = int(result["df_winners"]["is_below_median"].sum())
        grid_rows.append((n, result["n_splits"], below, result["pbo"], recorded, agrees, result["chance_level"]))
    pbo = pd.DataFrame(grid_rows, columns=[
        "trials", "splits", "below_median_winners", "observed_pbo", "archived_report_pbo",
        "agrees_with_archived_report", "chance_level",
    ])

    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("folds", folds), ("blocks", blocks), ("null_quantiles", nulls), ("grid_pbo", pbo)):
        frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fold_ax, null_ax, block_ax, grid_ax = axes.flat
    fig.suptitle(f"{'Full-stock' if universe == 'stellar' else 'ETF'} historical diagnostics")
    fold_ax.scatter(folds["is_sharpe"], folds["oos_sharpe"], s=20)
    fold_ax.set(xlabel="In-sample Sharpe", ylabel="Out-of-sample Sharpe", title="Recorded fold scores")

    error = [nulls["p50"] - nulls["p05"], nulls["p95"] - nulls["p50"]]
    null_ax.errorbar(nulls["p50"], nulls["method"], xerr=error, fmt="o", capsize=4, label="Median and 5–95% quantiles")
    null_ax.axvline(observed, color="#a93436", linestyle="--", label="Observed fold score")
    null_ax.set(xlabel="Fold score", xlim=(0, 1.04), title="Reported null quantiles")
    null_ax.legend(fontsize=8, loc="lower left")

    block_ax.plot(blocks["block_id"], blocks["mean_pbo_9splits"], "o-", label="Mean PBO")
    block_ax.plot(blocks["block_id"], blocks["mean_r_9splits"], "s--", label="Mean Pearson correlation")
    block_ax.set(xlabel="Block index", xticks=blocks["block_id"], ylabel="Statistic", title="Recorded block diagnostics")
    block_ax.legend(fontsize=8)

    grid_ax.plot(pbo["trials"], pbo["observed_pbo"], "o-", label="Observed share")
    grid_ax.plot(pbo["trials"], pbo["chance_level"], "s--", label="No-tie chance benchmark")
    grid_ax.set(xlabel="Trial budget", xticks=pbo["trials"], ylabel="PBO", ylim=(0, .55), title="Recomputed split PBO")
    grid_ax.legend(fontsize=8)
    fig.savefig(output / "market_diagnostics.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for universe in ("stellar", "etf"):
        build_universe(universe, args.output / universe)


if __name__ == "__main__":
    main()
