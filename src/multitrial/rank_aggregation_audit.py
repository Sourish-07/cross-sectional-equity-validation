"""Check whether mean common-reference rank and mean paired loss agree."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.multitrial.budget_rank_audit import TOL
from src.multitrial.matched_search_comparison import paired_rows


def aggregate(contrasts: pd.DataFrame) -> dict:
    """Average two paired contrasts within each dataset, in native loss units."""
    rank, loss = contrasts["rank_change"], contrasts["loss_change"]
    if ((rank.gt(TOL) & loss.lt(-TOL)) | (rank.lt(-TOL) & loss.gt(TOL))).any():
        raise ValueError("A common-reference rank reversed the within-fold loss direction")
    averages = contrasts.groupby("dataset")[["rank_change", "loss_change"]].mean()
    rank, loss = averages["rank_change"], averages["loss_change"]
    return {
        "datasets": len(averages),
        "mean_loss_differs": int(loss.abs().gt(TOL).sum()),
        "lower_rank_higher_loss": int((rank.lt(-TOL) & loss.gt(TOL)).sum()),
        "higher_rank_lower_loss": int((rank.gt(TOL) & loss.lt(-TOL)).sum()),
        "tied_rank_different_loss": int((rank.abs().le(TOL) & loss.abs().gt(TOL)).sum()),
    }


def from_budget(rows: pd.DataFrame) -> dict:
    return aggregate(pd.DataFrame({
        "dataset": rows["dataset"],
        "rank_change": rows["large_rank"] - rows["large_reference_small_winner"],
        "loss_change": rows["small_score"] - rows["large_score"],
    }))


def run(tabrepo: Path, arena: Path, overlap: Path, ucr: Path) -> dict:
    arena_splits = pd.read_parquet(arena)
    overlapping_names = json.loads(overlap.read_bytes())["overlapping_names"]
    return {
        "tabrepo": from_budget(pd.read_parquet(tabrepo)),
        "arena_screened": from_budget(arena_splits.loc[~arena_splits["dataset"].isin(overlapping_names)]),
        "ucr_equal_budget": aggregate(paired_rows(pd.read_parquet(ucr))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabrepo", type=Path, required=True)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--ucr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.tabrepo, args.arena, args.overlap, args.ucr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
