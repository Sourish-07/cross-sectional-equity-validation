"""Replay strict-median audits against policies defined before the test split."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.multitrial.T22_multitrial_pbo import calculate_pbo_stats
from src.multitrial.run_selection_audit import load_stellar
from src.multitrial.rank_replay_metrics import (
    BLOCKS, FIRST_YEAR, LOOKBACK_YEARS, REGIONS, TEST_YEARS,
    dataset_policy_decisions, first_daily_table, paired_counts, report_region,
    score_window, sharpe, summarize_tabular,
)
from src.reporting import sha256_src_tree


def verify_archive(numbers: Path, archive_path: Path, data: Path, stellar: pd.DataFrame) -> dict:
    """Verify selected numerical claims across TeX, submitted logs, and cached grids."""
    tex = numbers.read_text(encoding="utf-8-sig")
    mapping = {"T10": ("fold_score",), "T22": ("pbo_n7", "pbo_n15", "pbo_n30"),
               "T24": ("mean_pearson_r_n30",), "T25": ("implied1_pbo_n30", "abs_diff_obs_imp1_n30")}
    files = {"T10": "fold_score_summary", "T22": "multitrial_pbo",
             "T24": "within_split_r", "T25": "implied_pbo"}
    results = {}
    scores, _ = load_stellar(data)
    with ZipFile(archive_path) as archive:
        for universe, log_dir in (("stellar", "stellar"), ("etf", "stellar_etf")):
            verified = {}
            for prefix, keys in mapping.items():
                log = archive.read(f"anonymous_code/logs/{log_dir}/{prefix}_{files[prefix]}.txt").decode()
                for key in keys:
                    macro = prefix + key.replace("_", "").lower()
                    match = re.search(r"nm@" + universe + "@" + macro + r"\\endcsname\{([-\d.]+)\}", tex)
                    value = float(re.search(rf"(?m)^{key} = ([-\d.]+)", log).group(1))
                    if not np.isclose(float(match.group(1)), value, atol=0.000051, rtol=0):
                        raise ValueError(f"Archive and TeX disagree: {universe} {key}")
                    verified[key] = value
            grids = {}
            for count in (7, 15, 30):
                path = data / universe / "processed" / f"multi_trial_summaries_n{count}"
                result = calculate_pbo_stats(path, count)
                if result["n_splits"] != 45 or not np.isclose(result["pbo"], verified[f"pbo_n{count}"], atol=0.000001):
                    raise ValueError(f"Cached grid failed to replay {universe}, N={count}")
                grids[count] = result["pbo"]
            report = stellar.loc[stellar["dataset"].eq(universe)]
            replay = result["df_winners"].set_index("combo_id").sort_index()
            audit = report.set_index("split").sort_index()
            grid = scores.loc[scores["dataset"].eq(universe)]
            selected = grid.merge(replay[["trial_id", "is_below_median"]], left_on="split", right_index=True)
            winners = selected.loc[selected["trial_id"].eq(selected["candidate"])].set_index("split")
            maxima = grid.groupby("split")["validation"].max()
            if len(winners) != 45 or not winners["validation"].sort_index().eq(maxima).all():
                raise ValueError(f"Replayed winner is not a validation maximizer: {universe}")
            defaults = (grid.loc[grid["default"]].sort_values(["validation", "candidate"], ascending=[False, True])
                        .drop_duplicates("split").set_index("split")["test"])
            comparison = pd.DataFrame({
                "winner_test": winners["test"], "test_median": grid.groupby("split")["test"].median(),
                "below_pooled_median": winners["is_below_median"], "total_gain": winners["test"] - defaults,
            })
            results[universe] = {"archive_values": verified, "replayed_pbo": grids,
                                 "winner_tie_rule_disagreements": int(replay["trial_id"].ne(audit["candidate"]).sum()),
                                 "median_event_disagreements": int(replay["is_below_median"].ne(audit["below_pooled_median"]).sum()),
                                 "default_policy": paired_counts(comparison, "total_gain")}
        weight_code = "anonymous_code/src/pipeline/portfolio.py"
        results["portfolio_code_matches_current_checkout"] = (
            archive.read(weight_code).decode().splitlines() == Path("src/pipeline/portfolio.py").read_text().splitlines()
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "candidates": "25 value-weighted size/book-to-market cells, first daily table, USD",
        "policy": "Maximize annualized daily excess-return Sharpe using only the training window",
        "benchmarks": ["daily equal allocation over the same 25 cells", "regional market excess return"],
        "dates": [FIRST_YEAR, TEST_YEARS[-1]], "lookback_years": LOOKBACK_YEARS,
        "walk_forward_test_years": TEST_YEARS, "symmetric_blocks": BLOCKS,
        "primary_gate": "At least 25% of not-below-median selections lose to equal allocation in at least 3 of 4 walk-forward regions",
        "uncertainty": "Descriptive counts. Regional market years are dependent and symmetric splits overlap.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    archived = verify_archive(
        args.submission / "TMLR_Submission" / "numbers.tex", args.submission / "supplementary_code.zip",
        args.data, pd.read_csv(args.study / "stellar" / "stellar_splits.csv", float_precision="round_trip"),
    )
    report = {"submission_2": archived, "regions": {}, "input_sha256": {}, "source_tree_sha256": sha256_src_tree()}
    for region in REGIONS:
        paths = [args.inputs / f"{region}_{suffix}" for suffix in
                 ("25_Portfolios_ME_BE-ME_daily_CSV.zip", "3_Factors_Daily_CSV.zip")]
        portfolios, factors = map(first_daily_table, paths)
        if portfolios.shape[1] != 25:
            raise ValueError(f"Expected 25 candidate portfolios for {region}")
        rows, coverage = report_region(portfolios, factors)
        rows.to_csv(args.output / f"{region}.csv", index=False)
        report["regions"][region] = {"coverage": coverage}
        for mode, subset in rows.groupby("protocol"):
            report["regions"][region][mode] = {
                label: paired_counts(subset, column) for label, column in
                (("equal_weight", "equal_weight_gain"), ("market", "market_gain"))
            }
        for path in paths:
            report["input_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    counts = [row["walk_forward"]["equal_weight"] for row in report["regions"].values()]
    report["passes_primary_gate"] = sum(row["clear"] > 0 and 4 * row["clear_but_loses"] >= row["clear"]
                                        for row in counts) >= 3
    tab = pd.read_csv(args.study / "tabrepo" / "natural_splits.csv")
    report["tabrepo_validation_selected_default_policy"] = summarize_tabular(tab)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
