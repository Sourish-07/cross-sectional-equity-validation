"""T24: Within-split correlation analysis (Pearson r, Spearman rho, Kendall tau) between IS and OOS Sharpe.
Reports mean, median, SD, fraction of negative correlation splits, and delete-one-block jackknife SEs.
"""
import sys
import argparse
import datetime
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from src.config import get_universe_config
from src.reporting import save_report


def run_t24(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    grid_sizes = [7, 15, 30]

    body = f"""Within-Split Correlation Analysis (IS vs OOS Sharpe):
Universe: {universe}

Summary across Grid Sizes:
"""
    key_numbers = {}
    combo_pairs = list(combinations(range(10), 2))

    for n in grid_sizes:
        grid_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        combos = sorted(grid_dir.glob("combo_*.parquet"))
        if not combos:
            continue

        pearsons, spearmans, kendalls = [], [], []
        split_meta = []

        for cid, f in enumerate(combos):
            df = pd.read_parquet(f)
            if len(df) != n:
                continue
            is_sh = df["is_sharpe"].values
            oos_sh = df["oos_sharpe"].values

            r_p = float(np.corrcoef(is_sh, oos_sh)[0, 1])
            r_s, _ = spearmanr(is_sh, oos_sh)
            r_k, _ = kendalltau(is_sh, oos_sh)

            pearsons.append(r_p)
            spearmans.append(float(r_s))
            kendalls.append(float(r_k))
            b0, b1 = combo_pairs[cid]
            split_meta.append({"cid": cid, "b0": b0, "b1": b1, "rp": r_p, "rs": float(r_s)})

        p_arr = np.array(pearsons)
        s_arr = np.array(spearmans)
        k_arr = np.array(kendalls)
        df_meta = pd.DataFrame(split_meta)

        mean_p, med_p, sd_p = float(p_arr.mean()), float(np.median(p_arr)), float(p_arr.std())
        mean_s, med_s, sd_s = float(s_arr.mean()), float(np.median(s_arr)), float(s_arr.std())
        mean_k, med_k, sd_k = float(k_arr.mean()), float(np.median(k_arr)), float(k_arr.std())
        neg_p_share = float((p_arr < 0).mean())

        # Delete-one-block jackknife SE of mean Pearson and Spearman
        jack_p, jack_s = [], []
        for b in range(10):
            sub = df_meta[(df_meta["b0"] != b) & (df_meta["b1"] != b)]
            if len(sub) > 0:
                jack_p.append(sub["rp"].mean())
                jack_s.append(sub["rs"].mean())
        B = len(jack_p)
        jack_se_p = float(np.sqrt((B - 1) / B * np.sum((np.array(jack_p) - np.mean(jack_p)) ** 2)))
        jack_se_s = float(np.sqrt((B - 1) / B * np.sum((np.array(jack_s) - np.mean(jack_s)) ** 2)))

        body += f"""
--- Grid Size N={n} (M={n} trials, {len(p_arr)} splits) ---
- Pearson r:  Mean = {mean_p:.4f} (SE_jack = {jack_se_p:.4f}) | Median = {med_p:.4f} | SD = {sd_p:.4f}
- Spearman rho: Mean = {mean_s:.4f} (SE_jack = {jack_se_s:.4f}) | Median = {med_s:.4f} | SD = {sd_s:.4f}
- Kendall tau:  Mean = {mean_k:.4f} | Median = {med_k:.4f} | SD = {sd_k:.4f}
- Splits with negative Pearson r (r < 0): {neg_p_share * 100:.1f}% ({int((p_arr < 0).sum())}/{len(p_arr)})
"""

        key_numbers[f"mean_pearson_r_n{n}"] = mean_p
        key_numbers[f"jack_se_pearson_n{n}"] = jack_se_p
        key_numbers[f"mean_spearman_rho_n{n}"] = mean_s
        key_numbers[f"jack_se_spearman_n{n}"] = jack_se_s
        key_numbers[f"mean_kendall_tau_n{n}"] = mean_k
        key_numbers[f"share_neg_r_n{n}"] = neg_p_share

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T24",
        slug="within_split_r",
        universe=universe,
        command=f"python -m src.multitrial.T24_within_split_r --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Quantify within-split IS/OOS rank agreement and linear correlation.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document Pearson r, Spearman rho, and Kendall tau metrics across splits (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t24(args.universe)

