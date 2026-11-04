"""T26: Model family heterogeneity analysis (Linear vs Tree sub-grids).
Evaluates linear-only and tree-only sub-grid PBOs, family chance levels floor(M_f/2)/M_f,
within-split Pearson/Spearman correlation per family, implied PBOs, and winner tree share.
"""
import sys
import math
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import get_universe_config
from src.reporting import save_report
from src.multitrial.T25_implied_pbo import expected_max_normal, implied_pbo_closed_form, mc_exchangeable_pbo


def run_t26(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    n30_dir = cfg["multi_trial_n30"]

    combos = sorted(n30_dir.glob("combo_*.parquet"))
    if not combos:
        finished_at = datetime.datetime.now(datetime.timezone.utc)
        save_report(
            test_id="T26",
            slug="family_analysis",
            universe=universe,
            command=f"python -m src.multitrial.T26_family_analysis --universe {universe}",
            started_at=started_at,
            finished_at=finished_at,
            purpose="Analyze within-family correlation and PBO dynamics for linear vs tree models.",
            body="ERROR: No N=30 combo files found.",
            key_numbers={},
            criterion="Document linear vs tree family performance metrics (INFO)",
            status="INFO",
            raw_snapshot_path=cfg["raw_snapshot"],
            features_path=cfg["features"],
        )
        return

    lin_pbos, tree_pbos = [], []
    lin_rs, tree_rs = [], []
    lin_rhos, tree_rhos = [], []
    winner_is_tree_list = []

    for f in combos:
        df = pd.read_parquet(f)
        df_lin = df[df["trial_id"].str.startswith("sgd")].copy()
        df_tree = df[df["trial_id"].str.startswith("hgb")].copy()

        # Pooled winner
        w_pool = df.sort_values("is_sharpe", ascending=False).iloc[0]
        winner_is_tree_list.append("hgb" in w_pool["trial_id"])

        # Linear subgrid
        w_lin = df_lin.sort_values("is_sharpe", ascending=False).iloc[0]
        med_lin = df_lin["oos_sharpe"].median()
        lin_pbos.append(bool(w_lin["oos_sharpe"] < med_lin))
        r_p_lin = float(np.corrcoef(df_lin["is_sharpe"], df_lin["oos_sharpe"])[0, 1])
        r_s_lin, _ = spearmanr(df_lin["is_sharpe"], df_lin["oos_sharpe"])
        lin_rs.append(r_p_lin)
        lin_rhos.append(float(r_s_lin))

        # Tree subgrid
        w_tree = df_tree.sort_values("is_sharpe", ascending=False).iloc[0]
        med_tree = df_tree["oos_sharpe"].median()
        tree_pbos.append(bool(w_tree["oos_sharpe"] < med_tree))
        r_p_tree = float(np.corrcoef(df_tree["is_sharpe"], df_tree["oos_sharpe"])[0, 1])
        r_s_tree, _ = spearmanr(df_tree["is_sharpe"], df_tree["oos_sharpe"])
        tree_rs.append(r_p_tree)
        tree_rhos.append(float(r_s_tree))

    # Family counts for N=30: 10 linear, 20 tree
    M_lin, M_tree = 10, 20
    a_lin = expected_max_normal(M_lin)
    a_tree = expected_max_normal(M_tree)

    obs_pbo_lin = float(np.mean(lin_pbos))
    obs_pbo_tree = float(np.mean(tree_pbos))
    mean_r_lin = float(np.mean(lin_rs))
    mean_r_tree = float(np.mean(tree_rs))
    mean_rho_lin = float(np.mean(lin_rhos))
    mean_rho_tree = float(np.mean(tree_rhos))

    chance_lin = math.floor(M_lin / 2) / M_lin
    chance_tree = math.floor(M_tree / 2) / M_tree

    imp1_lin = float(np.mean([implied_pbo_closed_form(r, a_lin) for r in lin_rs]))
    imp1_tree = float(np.mean([implied_pbo_closed_form(r, a_tree) for r in tree_rs]))

    neg_r_lin_share = float((np.array(lin_rs) < 0).mean())
    neg_r_tree_share = float((np.array(tree_rs) < 0).mean())
    winner_tree_share = float(np.mean(winner_is_tree_list))

    body = f"""Model Family Heterogeneity Analysis (N=30 Grid: 10 Linear + 20 Tree Models):
Universe: {universe} ({len(combos)} splits analyzed)

Overall Winner Family Share:
- Fraction of Splits Won by Tree (HGB) Models: {winner_tree_share * 100:.1f}% ({int(sum(winner_is_tree_list))}/{len(winner_is_tree_list)})
- Fraction of Splits Won by Linear (SGD) Models: {(1.0 - winner_tree_share) * 100:.1f}%

Sub-Grid Performance by Model Family:
Metric                         | Linear Family (M=10) | Tree Family (M=20)
-------------------------------------------------------------------------
Observed Sub-Grid PBO          | {obs_pbo_lin:.4f}               | {obs_pbo_tree:.4f}
Theoretical Chance Level       | {chance_lin:.4f}               | {chance_tree:.4f}
Mean Within-Split Pearson r    | {mean_r_lin:.4f}               | {mean_r_tree:.4f}
Mean Within-Split Spearman rho | {mean_rho_lin:.4f}               | {mean_rho_tree:.4f}
Closed-Form Implied PBO (v1)   | {imp1_lin:.4f}               | {imp1_tree:.4f}
Share of Splits with r < 0     | {neg_r_lin_share * 100:.1f}%                | {neg_r_tree_share * 100:.1f}%
"""

    key_numbers = {
        "winner_tree_share": winner_tree_share,
        "obs_pbo_linear": obs_pbo_lin,
        "obs_pbo_tree": obs_pbo_tree,
        "mean_r_linear": mean_r_lin,
        "mean_r_tree": mean_r_tree,
        "mean_rho_linear": mean_rho_lin,
        "mean_rho_tree": mean_rho_tree,
        "implied_pbo_linear": imp1_lin,
        "implied_pbo_tree": imp1_tree,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T26",
        slug="family_analysis",
        universe=universe,
        command=f"python -m src.multitrial.T26_family_analysis --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Analyze family-specific correlation and PBO dynamics for linear vs tree models.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document linear vs tree family performance metrics (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t26(args.universe)

