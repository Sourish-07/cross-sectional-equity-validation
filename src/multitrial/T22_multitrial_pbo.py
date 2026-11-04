"""T22: Multi-trial Probability of Backtest Overfitting (PBO) across grid sizes N in {7, 15, 30}.
Calculates observed PBO, winner characteristics, family breakdown, and compares to theoretical chance floor(M/2)/M.
"""
import sys
import math
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report


def calculate_pbo_stats(grid_dir: Path, n_trials: int) -> dict:
    combos = sorted(grid_dir.glob("combo_*.parquet"))
    if not combos:
        return {"n_splits": 0, "pbo": np.nan}

    winner_records = []
    for f in combos:
        df = pd.read_parquet(f)
        if len(df) != n_trials:
            continue
        # In-sample winner
        winner = df.sort_values("is_sharpe", ascending=False).iloc[0]
        oos_median = df["oos_sharpe"].median()
        is_below_median = bool(winner["oos_sharpe"] < oos_median)
        winner_records.append({
            "combo_id": int(winner["combo_id"]),
            "trial_id": winner["trial_id"],
            "family": "linear" if "sgd" in winner["trial_id"] else "tree",
            "is_sharpe": float(winner["is_sharpe"]),
            "oos_sharpe": float(winner["oos_sharpe"]),
            "is_below_median": is_below_median,
        })

    df_winners = pd.DataFrame(winner_records)
    n_splits = len(df_winners)
    pbo = float(df_winners["is_below_median"].mean()) if n_splits > 0 else np.nan
    chance_level = math.floor(n_trials / 2) / n_trials

    tree_share = float((df_winners["family"] == "tree").mean()) if n_splits > 0 else 0.0

    return {
        "n_splits": n_splits,
        "n_trials": n_trials,
        "pbo": pbo,
        "chance_level": chance_level,
        "mean_is_sharpe": float(df_winners["is_sharpe"].mean()) if n_splits > 0 else np.nan,
        "mean_oos_sharpe": float(df_winners["oos_sharpe"].mean()) if n_splits > 0 else np.nan,
        "tree_share": tree_share,
        "df_winners": df_winners,
    }


def run_t22(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)

    grid_sizes = [7, 15, 30]
    results = {}

    for n in grid_sizes:
        grid_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        results[n] = calculate_pbo_stats(grid_dir, n)

    body = f"""Multi-Trial PBO Analysis across Grid Sizes:
Universe: {universe}

Summary Table:
Size (N) | Splits | Observed PBO | Exact Chance Level | Winner IS Sharpe | Winner OOS Sharpe | Winner Tree Share
"""
    for n in grid_sizes:
        res = results[n]
        body += (
            f"N={n:2d}     | {res['n_splits']:6d} | {res['pbo']:.4f}       | "
            f"{res['chance_level']:.4f}             | {res['mean_is_sharpe']:.4f}           | "
            f"{res['mean_oos_sharpe']:.4f}            | {res['tree_share']*100:.1f}%\n"
        )

    key_numbers = {
        f"pbo_n{n}": results[n]["pbo"] for n in grid_sizes
    }
    key_numbers.update({
        f"chance_n{n}": results[n]["chance_level"] for n in grid_sizes
    })
    key_numbers.update({
        f"tree_share_n{n}": results[n]["tree_share"] for n in grid_sizes
    })

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T22",
        slug="multitrial_pbo",
        universe=universe,
        command=f"python -m src.multitrial.T22_multitrial_pbo --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Quantify observed PBO across N=7, 15, 30 and compare against combinatorial chance levels.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document multi-trial PBO and winner performance across grid sizes (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t22(args.universe)

