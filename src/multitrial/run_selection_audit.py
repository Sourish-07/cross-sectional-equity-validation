"""Run the selection audit on published TabRepo scores or saved Stellar trials."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.multitrial.selection_audit import SCORE_COLUMNS, audit_selection, summarize_audit
from src.multitrial.tabrepo_scores import equal_budget_tabrepo, load_tabrepo


def load_stellar(data_root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    references = {"sgd": "sgd_alpha_0.0001", "hgb": "hgb_depth_3_iter_50"}
    parts = []
    hashes = {}
    for universe in ("stellar", "etf"):
        grid = data_root / universe / "processed" / "multi_trial_summaries_n30"
        files = sorted(grid.glob("combo_*.parquet"))
        if len(files) != 45:
            raise ValueError(f"Expected 45 completed splits in {grid}")
        for path in files:
            with path.open("rb") as stream:
                hashes[path.relative_to(data_root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
        data = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
        if list(sorted(data["combo_id"].unique())) != list(range(45)) or not data.groupby("combo_id").size().eq(30).all():
            raise ValueError(f"Incomplete or unexpected split IDs in {grid}")
        data = data.rename(columns={"combo_id": "split", "trial_id": "candidate", "is_sharpe": "validation", "oos_sharpe": "test"})
        data["dataset"] = universe
        data["family"] = data["candidate"].str.split("_", n=1).str[0]
        data["default"] = data["candidate"].eq(data["family"].map(references))
        parts.append(data[SCORE_COLUMNS])
    return pd.concat(parts, ignore_index=True), hashes


def run_selection_audit(
    output: Path, *, tabrepo: Path | None = None, stellar_data: Path | None = None,
    scores: Path | None = None,
) -> None:
    if sum(path is not None for path in (tabrepo, stellar_data, scores)) != 1:
        raise ValueError("Select exactly one source for the selection audit")
    if tabrepo is not None:
        tabrepo_scores, coverage, dataset_metadata = load_tabrepo(tabrepo)
        grids = {"natural": tabrepo_scores, "equal_budget_20": equal_budget_tabrepo(tabrepo_scores, 20)}
        input_path = tabrepo
    elif stellar_data is not None:
        stellar_scores, hashes = load_stellar(stellar_data)
        grids = {"stellar": stellar_scores}
        coverage = {
            "note": "The two universes share observations. Reported separately and descriptively.",
            "input_sha256": hashes,
        }
        input_path = None
    else:
        grids = {"scores": pd.read_parquet(scores)}
        coverage = {}
        input_path = scores

    if input_path:
        with input_path.open("rb") as stream:
            coverage["input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    summaries = {"coverage": coverage}
    for name, grid in grids.items():
        report = audit_selection(grid)
        if tabrepo is not None:
            report = report.merge(dataset_metadata, on="dataset", validate="many_to_one")
        report.to_csv(output / f"{name}_splits.csv", index=False)
        if stellar_data is not None:
            summaries[name] = {
                dataset: summarize_audit(group, draws=0) for dataset, group in report.groupby("dataset")
            }
        else:
            summaries[name] = summarize_audit(report)
            if tabrepo is not None:
                summaries[f"{name}_by_problem_type"] = {
                    kind: summarize_audit(group) for kind, group in report.groupby("problem_type")
                }
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--tabrepo", type=Path, help="Published TabRepo configs.csv table")
    sources.add_argument("--stellar-data", type=Path, help="Local data directory with the saved 30-candidate grids")
    sources.add_argument("--scores", type=Path, help="Parquet score table in audit schema")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_selection_audit(args.output, tabrepo=args.tabrepo, stellar_data=args.stellar_data, scores=args.scores)
    print(f"Wrote audit results to {args.output}")


if __name__ == "__main__":
    main()
