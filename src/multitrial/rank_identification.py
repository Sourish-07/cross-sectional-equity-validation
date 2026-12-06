"""Sharp sign identification when only a midrank and reference size survive."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def feasible_default_outcomes(rank: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Return feasible (win, tie, loss) for a winner distinct from its default."""
    doubled_points = 2 * count * rank
    points = np.rint(doubled_points).astype(int)
    if np.any(count < 2) or not np.allclose(doubled_points, points, atol=1e-8, rtol=0):
        raise ValueError("Expected midranks with at least the winner and a distinct default")
    remaining = points[:, None] - 1 - np.arange(3)
    return (remaining >= 0) & (remaining <= 2 * (count[:, None] - 2))


def summarize_identification(report: pd.DataFrame) -> dict:
    changed = report.loc[~report["winner_is_default"]]
    gain = changed["tuning_gain"].to_numpy()
    actual = np.sign(-gain).astype(int) + 1
    stats = {"changed_winners": len(changed)}
    for label, rank, size in (
        ("pooled", "pooled_loss_rank", "candidate_count"),
        ("within_family", "matched_loss_rank", "family_candidate_count"),
    ):
        possible = feasible_default_outcomes(changed[rank].to_numpy(), changed[size].to_numpy())
        if not possible[np.arange(len(actual)), actual].all():
            raise ValueError("Observed gain contradicts the rank-only feasible set")
        stats[label] = {
            "sign_identified": int((possible.sum(axis=1) == 1).sum()),
            "both_win_and_loss_feasible": int((possible[:, 0] & possible[:, 2]).sum()),
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        path.name: summarize_identification(pd.read_csv(path, float_precision="round_trip"))
        for path in args.tables
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
