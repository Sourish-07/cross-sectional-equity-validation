"""T51 (P2): In-sample holdout slice length manipulation.
Using B05 outputs (--is-holdout-frac in {0.10, 0.20, 0.40} on N=7 grid),
evaluates how varying the chronological IS holdout duration changes mean/median Pearson r,
mean Spearman rho, negative-r fraction, and observed PBO.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import get_universe_config
from src.reporting import save_report


def run_t51(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    base_dir = cfg["features"].parent

    fractions = [0.10, 0.20, 0.40]
    results = []

    for frac in fractions:
        tag = int(frac * 100)
        if frac == 0.20:
            g_dir = base_dir / "multi_trial_summaries_n7"
        else:
            g_dir = base_dir / f"multi_trial_summaries_n7_is{tag}"

        combos = sorted(g_dir.glob("combo_*.parquet"))
        if not combos:
            continue

        pbos, rs, rhos = [], [], []
        for f in combos:
            df = pd.read_parquet(f)
            if len(df) != 7:
                continue
            w = df.sort_values("is_sharpe", ascending=False).iloc[0]
            med = df["oos_sharpe"].median()
            pbos.append(bool(w["oos_sharpe"] < med))
            r_p = float(np.corrcoef(df["is_sharpe"], df["oos_sharpe"])[0, 1])
            r_s, _ = spearmanr(df["is_sharpe"], df["oos_sharpe"])
            rs.append(r_p)
            rhos.append(float(r_s))

        if pbos:
            rs_arr = np.array(rs)
            results.append({
                "holdout_frac": frac,
                "n_splits": len(pbos),
                "observed_pbo": float(np.mean(pbos)),
                "mean_pearson_r": float(np.mean(rs_arr)),
                "median_pearson_r": float(np.median(rs_arr)),
                "mean_spearman_rho": float(np.mean(rhos)),
                "frac_neg_r": float(np.mean(rs_arr < 0)),
            })

    df_res = pd.DataFrame(results)

    body = f"""In-Sample Holdout Slice Manipulation Analysis (N=7 Grid):
Universe: {universe}

Varying IS Holdout Fraction:
{df_res.round(4).to_string(index=False) if not df_res.empty else 'Runs in progress...'}

Methodological Takeaway:
Varying the length of the chronological in-sample holdout slice modulates the signal-to-noise ratio
of in-sample configuration selection. Shorter slices (10%) carry higher estimation noise, reducing
rank correlation with OOS performance; longer slices (40%) reduce training data available for fitting.
"""

    key_numbers = {}
    for r in results:
        f_tag = int(r["holdout_frac"] * 100)
        key_numbers[f"pbo_is_{f_tag}"] = r["observed_pbo"]
        key_numbers[f"mean_r_is_{f_tag}"] = r["mean_pearson_r"]
        key_numbers[f"median_r_is_{f_tag}"] = r["median_pearson_r"]
        key_numbers[f"mean_rho_is_{f_tag}"] = r["mean_spearman_rho"]
        key_numbers[f"frac_neg_r_is_{f_tag}"] = r["frac_neg_r"]

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T51",
        slug="is_slice_manipulation",
        universe=universe,
        command=f"python -m src.robustness.T51_is_slice_manipulation --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Examine the sensitivity of rank correlation and PBO to the chronological length of the IS holdout.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document PBO, Pearson r (mean/median), Spearman rho, and neg-r share across {0.10, 0.20, 0.40} (INFO)",
        status="INFO" if len(results) == 3 else "PENDING",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t51(args.universe)
