"""T29: Two-way ANOVA variance decomposition of OOS Sharpe ratios.
Decomposes total variance into:
(1) Split share (market macro-regime variation across time)
(2) Persistent configuration share (model fixed effects)
(3) Residual interaction share
Evaluates pooled grids and family subsets for N in {7, 15, 30}.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config
from src.reporting import save_report


def run_t29(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    grid_sizes = [7, 15, 30]

    body = f"""Two-Way ANOVA Variance Decomposition of OOS Sharpe:
Universe: {universe}

ANOVA Formula:
SS_total = SS_splits + SS_configs + SS_interaction
Variance Shares: eta^2_split = SS_split / SS_total, eta^2_config = SS_config / SS_total

Decomposition Table:
Grid Size | Model Scope | Split Share (Regime) | Config Share (Model) | Residual Interaction
"""
    key_numbers = {}

    for n in grid_sizes:
        grid_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        combos = sorted(grid_dir.glob("combo_*.parquet"))
        if not combos:
            continue

        frames = [pd.read_parquet(f) for f in combos]
        df_all = pd.concat(frames, ignore_index=True)

        scopes = [("Pooled", df_all)]
        if n == 30:
            scopes.append(("Linear", df_all[df_all["trial_id"].str.startswith("sgd")]))
            scopes.append(("Tree", df_all[df_all["trial_id"].str.startswith("hgb")]))

        for scope_name, df_sub in scopes:
            y = df_sub["oos_sharpe"].values
            grand_mean = y.mean()
            ss_total = np.sum((y - grand_mean) ** 2)

            # Split effects
            split_means = df_sub.groupby("combo_id")["oos_sharpe"].transform("mean").values
            ss_split = np.sum((split_means - grand_mean) ** 2)

            # Config effects
            config_means = df_sub.groupby("trial_id")["oos_sharpe"].transform("mean").values
            ss_config = np.sum((config_means - grand_mean) ** 2)

            ss_residual = max(0.0, ss_total - ss_split - ss_config)

            share_split = float(ss_split / (ss_total + 1e-12))
            share_config = float(ss_config / (ss_total + 1e-12))
            share_residual = float(ss_residual / (ss_total + 1e-12))

            body += (
                f"N={n:2d}      | {scope_name:11s} | {share_split * 100:6.2f}%              | "
                f"{share_config * 100:6.2f}%              | {share_residual * 100:6.2f}%\n"
            )

            tag = f"{scope_name.lower()}_n{n}"
            key_numbers[f"share_split_{tag}"] = share_split
            key_numbers[f"share_config_{tag}"] = share_config
            key_numbers[f"share_resid_{tag}"] = share_residual

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T29",
        slug="variance_decomposition",
        universe=universe,
        command=f"python -m src.multitrial.T29_variance_decomposition --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Decompose OOS Sharpe variance into temporal split share vs persistent model share.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document ANOVA variance shares across grid sizes and families (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t29(args.universe)

