"""Measure how nested hyperparameter searches change both winners and rank references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.multitrial.pmlb_policy_replication import DATASETS
from src.multitrial.tabrepo_scores import load_tabrepo
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS
from src.multitrial.tabarena_policy_audit import load_scores, normalize


TOL = 1e-12
KEYS = ["dataset", "split"]


def midrank(reference: np.ndarray, score: float) -> float:
    """Normalized loss midrank for higher-is-better scores, including ties."""
    return float((np.count_nonzero(reference > score) + 0.5 * np.count_nonzero(reference == score)) / len(reference))


def compatible_loss_changes(n: int, m: int, old_rank: float, new_rank: float) -> frozenset[int]:
    """Possible signs of new loss minus old loss from two nested-grid midranks."""
    if n < 1 or m < 1:
        raise ValueError("Both old and added panels must be nonempty")
    old_mass, new_mass = 2 * n * old_rank, 2 * (n + m) * new_rank
    a, b = round(old_mass), round(new_mass)
    if (not np.isclose(a, old_mass, atol=TOL, rtol=0) or not np.isclose(b, new_mass, atol=TOL, rtol=0)
            or not 1 <= a < 2 * n or not 1 <= b < 2 * (n + m)):
        raise ValueError("Invalid midrank for the declared panel size")
    parity = (a - 1) % 2
    ranges = (
        (-1, 1, a + 2 * m - 2 - parity),
        (0, a + 1, a + 2 * m - 1),
        (1, a + 2 + parity, 2 * (n + m) - 1),
    )
    return frozenset(sign for sign, lower, upper in ranges if lower <= b <= upper)


def compare_budgets(scores: pd.DataFrame, small: int, large: int) -> pd.DataFrame:
    if not 0 < small < large:
        raise ValueError("Require a positive, strictly nested search budget")
    order = scores.sort_values(["validation", "default", "candidate"], ascending=[False, False, True])
    records = []
    for (task, fold), grid in order.groupby(KEYS, observed=True, sort=True):
        before = grid[grid["index"] <= small]
        after = grid[grid["index"] <= large]
        winner_before = before.iloc[0]
        winner_after = after.iloc[0]
        baseline = before[before["default"]].iloc[0]
        old, new = float(winner_before["test"]), float(winner_after["test"])
        ref_before, ref_after = before["test"].to_numpy(), after["test"].to_numpy()
        r00, r11 = midrank(ref_before, old), midrank(ref_after, new)
        r01 = midrank(ref_before, new)
        r10 = midrank(ref_after, old)
        # Average both paths through the four cells to remove path dependence.
        winner_effect = ((r01 - r00) + (r11 - r10)) / 2
        reference_effect = ((r10 - r00) + (r11 - r01)) / 2
        if not np.isclose(r11 - r00, winner_effect + reference_effect, atol=TOL, rtol=0):
            raise AssertionError("Midrank decomposition failed")
        records.append({
            "dataset": task, "split": fold, "small_winner": winner_before["candidate"],
            "large_winner": winner_after["candidate"], "default": baseline["candidate"],
            "small_score": old, "large_score": new, "default_score": float(baseline["test"]),
            "small_size": len(before), "large_size": len(after),
            "small_rank": r00, "large_rank": r11, "small_reference_large_winner": r01,
            "large_reference_small_winner": r10, "winner_effect": winner_effect,
            "reference_effect": reference_effect,
        })
    return pd.DataFrame.from_records(records)


def summarize(rows: pd.DataFrame) -> dict:
    rank = rows["large_rank"] - rows["small_rank"]
    larger_worse = rows["large_score"] < rows["small_score"] - TOL
    contrary = larger_worse & rank.lt(-TOL)
    # Fixed-reference rank and score directions must agree weakly on every split.
    if (larger_worse & rows["large_rank"].lt(rows["large_reference_small_winner"] - TOL)).any():
        raise ValueError("Worse score improved rank on a fixed reference")
    if (contrary & rows["reference_effect"].ge(-TOL)).any():
        raise ValueError("Opposite directions require a favorable reference effect")
    material = (rows["default_score"].lt(0)
                & (rows["small_score"] - rows["large_score"]).ge(-0.01 * rows["default_score"] - TOL))
    by_task = rows.assign(opposite=contrary).groupby("dataset")["opposite"].mean().to_numpy()
    changed_rows = rows[rows["small_winner"].ne(rows["large_winner"])]
    compatible = []
    for row in changed_rows.itertuples():
        signs = compatible_loss_changes(row.small_size, row.large_size - row.small_size, row.small_rank, row.large_rank)
        actual = int(np.sign(row.small_score - row.large_score))
        if actual not in signs:
            raise ValueError("Observed loss change is incompatible with saved midranks")
        compatible.append(signs)
    rng = np.random.default_rng(AUDIT_SEED)
    bootstrap = by_task[rng.integers(len(by_task), size=(BOOTSTRAP_DRAWS, len(by_task)))].mean(axis=1)
    return {
        "datasets": len(by_task), "splits": len(rows),
        "changed": len(changed_rows),
        "sign_identified": sum(len(signs) == 1 for signs in compatible),
        "strictly_opposite_signs_possible": sum({-1, 1} <= signs for signs in compatible),
        "worse": int(larger_worse.sum()), "opposite": int(contrary.sum()),
        "material_opposite": int((contrary & material).sum()),
        "favorable_flip_worse": int((larger_worse & rows["small_rank"].ge(0.5) & rows["large_rank"].lt(0.5)).sum()),
        "cross_default": int((contrary & rows["small_score"].ge(rows["default_score"] - TOL)
                              & rows["large_score"].lt(rows["default_score"] - TOL)).sum()),
        "affected_tasks": int(np.count_nonzero(by_task)),
        "task_weighted_rate": float(by_task.mean()),
        "dataset_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def permuted_prefixes(scores: pd.DataFrame, small: int = 5, large: int = 20) -> pd.DataFrame:
    """Change the order of the fixed larger grid consistently across folds."""
    rng = np.random.default_rng(AUDIT_SEED)
    pool = scores.loc[scores["index"].le(large)].copy()
    families = sorted(pool.loc[~pool["default"], "family"].unique())
    memberships = [{
        family: rng.choice(np.arange(1, large + 1), size=small, replace=False)
        for family in families
    } for _ in range(16)]
    records = []
    ordered = pool.sort_values(["validation", "default", "candidate"], ascending=[False, False, True])
    for (task, fold), grid in ordered.groupby(KEYS, observed=True, sort=True):
        family, index = grid["family"].to_numpy(), grid["index"].to_numpy()
        test = grid["test"].to_numpy()
        for draw, selection in enumerate(memberships):
            eligible = index == 0
            for name, indices in selection.items():
                eligible |= (family == name) & np.isin(index, indices)
            small_panel = test[eligible]
            worse = test[0] < small_panel[0] - TOL
            better_rank = midrank(test, test[0]) < midrank(small_panel, small_panel[0]) - TOL
            records.append((task, fold, draw, bool(worse and better_rank)))
    return pd.DataFrame(records, columns=[*KEYS, "draw", "opposite"])


def run(tabrepo: Path, arena: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "primary": "5 to 20 indexed random trials per tunable family, same defaults and folds",
        "primary_endpoint": "Strictly lower midrank and strictly worse test loss on the same fold",
        "secondary": "TabArena 20 to 200 trials per tree family; this budget pair was previously examined for other outcomes",
        "material": "Increase in test error at least 1% of positive default-policy test error in that fold",
        "families": "TabRepo families with complete c1 + r1..r20 per split; TabArena four previously audited families",
        "screen": "TabArena names absent from prior tabular cohorts and candidate allowlist, including known aliases",
        "order_sensitivity": "16 fixed-seed independent draws of 5 out of the first 20 per family, shared across folds",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    repo, _, _ = load_tabrepo(tabrepo)
    repo_names = set(repo["dataset"].map(normalize))
    repo = repo.loc[repo["tag"].str.fullmatch(r"c1|r[1-9][0-9]*")].copy()
    repo["index"] = repo["tag"].str[1:].astype(int).mask(repo["default"], 0)
    repo = repo.loc[repo["index"].le(20)]
    cells = repo.groupby([*KEYS, "family"], observed=True)["index"].transform("nunique")
    repo = repo.loc[cells.eq(21)]
    repo = repo.loc[repo.groupby(KEYS, observed=True)["family"].transform("nunique").ge(2)]
    arena_scores, arena_hashes = load_scores(arena)
    prior_names = repo_names | set(map(normalize, DATASETS))
    overlap = sorted(set(arena_scores.loc[arena_scores["dataset"].map(normalize).isin(prior_names), "dataset"]))
    settings = (
        ("tabrepo", repo, 5, 20),
        ("arena", arena_scores, 5, 20),
        ("arena_large", arena_scores, 20, 200),
    )
    results = {}
    for name, grid, small, large in settings:
        report = compare_budgets(grid, small, large)
        report.to_parquet(output / f"{name}.parquet", index=False)
        results[name] = {"all": summarize(report)}
        if name != "tabrepo":
            results[name]["screened"] = summarize(report.loc[~report["dataset"].isin(overlap)])
        if small == 5:
            prefixes = permuted_prefixes(grid if name == "tabrepo" else grid.loc[~grid["dataset"].isin(overlap)])
            prefixes.to_parquet(output / f"{name}_permuted.parquet", index=False)
    with tabrepo.open("rb") as stream:
        repo_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {"results": results, "overlapping_names": overlap, "tabrepo_sha256": repo_hash, "arena": arena_hashes}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabrepo", type=Path, required=True)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.tabrepo, args.arena, args.output)
