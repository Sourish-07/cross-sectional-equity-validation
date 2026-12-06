"""Audit which winner comparisons can be recovered without saving test losses."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from src.multitrial.rank_panel_certificate import PanelOverlap, possible_loss_signs, rounded_mass_range
from src.multitrial.selection_audit import AUDIT_SEED
from src.multitrial.tabarena_policy_audit import TUNABLE, load_scores


def winner_rows(rows: pd.DataFrame) -> dict:
    key = lambda record: (-record.validation, not record.default, record.candidate)
    members = list(rows.itertuples(index=False))
    winner = min(members, key=key)
    rank_mass = sum(2 if row.test > winner.test else int(row.test == winner.test) for row in members)
    return {"winner": winner.candidate, "score": winner.test, "mass": rank_mass,
            "ids": frozenset(row.candidate for row in members)}


def audit_pair(left: dict, right: dict) -> dict | None:
    u, v = left["winner"], right["winner"]
    if u == v:
        if left["score"] != right["score"]:
            raise ValueError("The same candidate has different test scores")
        return None
    common = left["ids"] & right["ids"]
    return {
        "n_left": len(left["ids"]), "n_right": len(right["ids"]),
        "common_others": len(common - {u, v}), "v_in_left": v in left["ids"], "u_in_right": u in right["ids"],
        "left_mass": left["mass"], "right_mass": right["mass"],
        "actual_sign": int(np.sign(left["score"] - right["score"])),
    }


def summarize(records: pd.DataFrame) -> dict:
    result = {"fold_comparisons": len(records), "changed_winners": 0, "different_losses": 0}
    for label in ("exact", "rounded_5pct", "cross_membership_only"):
        result[label] = {"identified": 0, "both_strict_signs_possible": 0}
    for row in records.itertuples(index=False):
        if not row.changed:
            continue
        result["changed_winners"] += 1
        result["different_losses"] += int(row.actual_sign != 0)
        shape = PanelOverlap(int(row.n_left), int(row.n_right), int(row.common_others),
                             bool(row.v_in_left), bool(row.u_in_right))
        extents = (int(row.left_mass), int(row.right_mass))
        exact = [(value, value) for value in extents]
        sizes = (shape.left_size, shape.right_size)
        scale = 20
        display = [round(Fraction(scale * mass, 2 * n)) for mass, n in zip(extents, sizes)]
        rounded = [rounded_mass_range(n, value, scale) for n, value in zip(sizes, display)]
        cross_only = PanelOverlap(shape.left_size, shape.right_size, 0,
                                  shape.right_winner_in_left, shape.left_winner_in_right)
        candidates = {
            "exact": possible_loss_signs(shape, *exact),
            "rounded_5pct": possible_loss_signs(shape, *rounded),
            "cross_membership_only": possible_loss_signs(cross_only, *exact),
        }
        for label, signs in candidates.items():
            if int(row.actual_sign) not in signs or not candidates["exact"] <= signs:
                raise ValueError("Sign certificate contradicts stored losses or reduced information")
            result[label]["identified"] += len(signs) == 1
            result[label]["both_strict_signs_possible"] += {-1, 1} <= signs
    return result


def paired(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "split"]
    left_summaries = {key: winner_rows(rows) for key, rows in left.groupby(keys)}
    right_summaries = {key: winner_rows(rows) for key, rows in right.groupby(keys)}
    if left_summaries.keys() != right_summaries.keys():
        raise ValueError("Expected the same splits in both searches")
    results = []
    for (dataset, split), left_winner in left_summaries.items():
        result = audit_pair(left_winner, right_summaries[dataset, split])
        results.append({"dataset": dataset, "split": split, "changed": result is not None, **(result or {})})
    return pd.DataFrame.from_records(results)


def tabarena_pairs(scores: pd.DataFrame, shared: int) -> pd.DataFrame:
    rng = np.random.default_rng(AUDIT_SEED)
    records = []
    for draw in range(8):
        left = scores["default"].copy()
        right = scores["default"].copy()
        for family in TUNABLE:
            within = scores["family"].eq(family)
            order = rng.permutation(np.arange(1, 201))
            prefix = order[:shared]
            # Disjoint suffixes make the number of common proposals reproducible.
            first = np.concatenate((prefix, order[shared:20]))
            second = np.concatenate((prefix, order[20:40 - shared]))
            left |= within & scores["index"].isin(first)
            right |= within & scores["index"].isin(second)
        if not scores.loc[left].groupby(["dataset", "split"]).size().eq(44).all():
            raise ValueError("Incomplete left grid")
        if not scores.loc[right].groupby(["dataset", "split"]).size().eq(44).all():
            raise ValueError("Incomplete right grid")
        records.append(paired(scores.loc[left], scores.loc[right]).assign(draw=draw))
    return pd.concat(records, ignore_index=True)


def run(tabarena: Path, overlap: Path, ucr: Path, output: Path) -> None:
    prior = json.loads(overlap.read_bytes())
    grid, hashes = load_scores(tabarena)
    screened = grid.loc[~grid["dataset"].isin(prior["overlapping_names"])]
    ledger = pd.read_parquet(ucr)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"tabarena": "8 draws, 20 random settings per tree family, 4 shared defaults",
                "tabarena_shared_random_settings_per_tree_family": [5, 18],
                "ucr": "Compare the two already refit validation-selected UCR arms on their own panels",
                "screening": "Same known-overlap names as nested TabArena audit",
                "precision": "Round normalized midrank to nearest five percentage points, ties to even",
                "seed": AUDIT_SEED, "input_sha256": hashes}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    conditions = {
        "ucr": paired(ledger.loc[ledger["method"].eq("random")], ledger.loc[ledger["method"].eq("gp_ucb")]),
        "arena_low": tabarena_pairs(screened, 5),
        "arena_high": tabarena_pairs(screened, 18),
    }
    summary = {}
    for key, records in conditions.items():
        records.to_parquet(output / f"{key}.parquet", index=False)
        summary[key] = summarize(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabarena", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--ucr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.tabarena, args.overlap, args.ucr, args.output)
