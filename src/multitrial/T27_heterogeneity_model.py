"""T27: Two-group family heterogeneity simulation model.
Simulates a two-group mixture (linear + tree) matching the observed family-specific
correlations r_f and in-sample dispersions SD_f to explain pooled multi-trial PBO.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report


def run_t27(universe: str, n_draws: int = 200_000) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    rng = np.random.default_rng(MASTER_SEED)

    grid_sizes = {
        7: (4, 3),    # 4 linear, 3 tree
        15: (10, 5),  # 10 linear, 5 tree
        30: (10, 20), # 10 linear, 20 tree
    }

    # Load empirical N=30 family stats from checkpoints
    n30_dir = cfg["multi_trial_n30"]
    combos = sorted(n30_dir.glob("combo_*.parquet"))

    if not combos:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="T27",
            slug="heterogeneity_model",
            universe=universe,
            command=f"python -m src.multitrial.T27_heterogeneity_model --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Evaluate two-group mixture model accounting for family heterogeneity in PBO.",
            body="ERROR: No N=30 combo files found.",
            key_numbers={},
            criterion="Simulate two-group mixture PBO across grid sizes (INFO)",
            status="INFO",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    lin_rs, tree_rs = [], []
    lin_sds, tree_sds = [], []
    obs_pbos = {}

    for n in [7, 15, 30]:
        g_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        fs = sorted(g_dir.glob("combo_*.parquet"))
        if fs:
            pbos = []
            for f in fs:
                df = pd.read_parquet(f)
                if len(df) == n:
                    w = df.sort_values("is_sharpe", ascending=False).iloc[0]
                    pbos.append(bool(w["oos_sharpe"] < df["oos_sharpe"].median()))
            obs_pbos[n] = float(np.mean(pbos)) if pbos else 0.0

    for f in combos:
        df = pd.read_parquet(f)
        df_lin = df[df["trial_id"].str.startswith("sgd")]
        df_tree = df[df["trial_id"].str.startswith("hgb")]

        lin_rs.append(float(np.corrcoef(df_lin["is_sharpe"], df_lin["oos_sharpe"])[0, 1]))
        tree_rs.append(float(np.corrcoef(df_tree["is_sharpe"], df_tree["oos_sharpe"])[0, 1]))
        lin_sds.append(float(df_lin["is_sharpe"].std()))
        tree_sds.append(float(df_tree["is_sharpe"].std()))

    mean_r_lin = float(np.mean(lin_rs))
    mean_r_tree = float(np.mean(tree_rs))
    mean_sd_lin = float(np.mean(lin_sds))
    mean_sd_tree = float(np.mean(tree_sds))

    body = f"""Two-Group Model Family Heterogeneity Simulation:
Universe: {universe} ({n_draws:,} Monte Carlo draws per grid size)

Empirical Family Parameters (from N=30 splits):
- Linear Family: Mean Pearson r = {mean_r_lin:.4f}, IS Dispersion SD = {mean_sd_lin:.4f}
- Tree Family:   Mean Pearson r = {mean_r_tree:.4f}, IS Dispersion SD = {mean_sd_tree:.4f}

Simulation Results:
Grid Size | Composition (Lin/Tree) | Observed Pooled PBO | Predicted Mixture PBO | Difference
"""
    key_numbers = {
        "mean_r_lin": mean_r_lin,
        "mean_r_tree": mean_r_tree,
        "mean_sd_lin": mean_sd_lin,
        "mean_sd_tree": mean_sd_tree,
    }

    for n, (n_lin, n_tree) in grid_sizes.items():
        # Simulate bivariate normal for linear family
        z_lin_is = rng.standard_normal((n_draws, n_lin)) * mean_sd_lin
        eta_lin = rng.standard_normal((n_draws, n_lin))
        z_lin_oos = mean_r_lin * (z_lin_is / (mean_sd_lin + 1e-12)) + np.sqrt(max(0.0, 1.0 - mean_r_lin**2)) * eta_lin

        # Simulate bivariate normal for tree family
        z_tree_is = rng.standard_normal((n_draws, n_tree)) * mean_sd_tree
        eta_tree = rng.standard_normal((n_draws, n_tree))
        z_tree_oos = mean_r_tree * (z_tree_is / (mean_sd_tree + 1e-12)) + np.sqrt(max(0.0, 1.0 - mean_r_tree**2)) * eta_tree

        # Combine pools
        is_all = np.hstack([z_lin_is, z_tree_is])
        oos_all = np.hstack([z_lin_oos, z_tree_oos])

        winners = np.argmax(is_all, axis=1)
        row_idx = np.arange(n_draws)
        winner_oos = oos_all[row_idx, winners]
        medians = np.median(oos_all, axis=1)

        sim_pbo = float((winner_oos < medians).mean())
        obs_val = obs_pbos.get(n, np.nan)
        diff_val = abs(obs_val - sim_pbo) if not np.isnan(obs_val) else np.nan

        body += (
            f"N={n:2d}      | {n_lin:2d} Lin / {n_tree:2d} Tree     | "
            f"{obs_val:.4f}              | {sim_pbo:.4f}                 | {diff_val:.4f}\n"
        )
        key_numbers[f"sim_pbo_mixture_n{n}"] = sim_pbo
        key_numbers[f"obs_pbo_n{n}"] = obs_val

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T27",
        slug="heterogeneity_model",
        universe=universe,
        command=f"python -m src.multitrial.T27_heterogeneity_model --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Evaluate two-group mixture model accounting for family heterogeneity in PBO.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document two-group predicted vs observed PBO across grid sizes (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t27(args.universe)

