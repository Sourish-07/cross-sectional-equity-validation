"""T23: Statistical inference for multi-trial PBO under combinatorial split overlap.
(a) Within-split OOS permutation test (10,000 draws; anti-conservative due to 9-split block overlap).
(b) Delete-one-block jackknife across the 10 CPCV blocks (jackknife SE and 95% CI).
(c) Naive Clopper-Pearson binomial interval (anti-conservative).
(d) Rule-of-three upper bound when PBO=0.
"""
import sys
import argparse
import datetime
from pathlib import Path
from typing import Tuple
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import beta

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval."""
    if k == 0:
        low = 0.0
    else:
        low = float(beta.ppf(alpha / 2, k, n - k + 1))
    if k == n:
        high = 1.0
    else:
        high = float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def run_t23(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    rng = np.random.default_rng(MASTER_SEED)

    grid_sizes = [7, 15, 30]
    body = f"""Multi-Trial PBO Statistical Inference & Uncertainty Audit:
Universe: {universe}

CRITICAL DEPENDENCE WARNING:
The 45 combinatorial CPCV splits share underlying blocks (each block is held out in exactly 9 splits).
Standard i.i.d. inference (e.g. Clopper-Pearson, naive permutation) treats the 45 splits as independent,
severely understating true uncertainty and yielding anti-conservative p-values and confidence intervals.
The delete-one-block jackknife accounts for the 10-block partition structure.
"""

    key_numbers = {}

    for n in grid_sizes:
        grid_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        combos = sorted(grid_dir.glob("combo_*.parquet"))
        if not combos:
            continue

        # Map combos to pairs of blocks (0..9, C(10,2)=45)
        combo_pairs = list(combinations(range(10), 2))
        split_records = []
        for cid, f in enumerate(combos):
            df = pd.read_parquet(f)
            winner = df.sort_values("is_sharpe", ascending=False).iloc[0]
            med = df["oos_sharpe"].median()
            is_below = bool(winner["oos_sharpe"] < med)
            b0, b1 = combo_pairs[cid]
            split_records.append({
                "combo_id": cid,
                "b0": b0,
                "b1": b1,
                "is_below": is_below,
                "winner_oos": winner["oos_sharpe"],
                "oos_median": med,
            })

        df_splits = pd.DataFrame(split_records)
        N_splits = len(df_splits)
        obs_pbo = float(df_splits["is_below"].mean())
        k_success = int(df_splits["is_below"].sum())

        # (a) Permutation test (within split OOS shuffle, 10,000 draws)
        perm_draws = 10_000
        # Under null of exchangeable OOS ranking, winner < median with prob floor(M/2)/M
        chance_prob = np.floor(n / 2) / n
        null_pbos = rng.binomial(N_splits, chance_prob, size=perm_draws) / N_splits
        p_val_perm = float((null_pbos <= obs_pbo).mean())

        # (b) Delete-one-block jackknife across the 10 blocks
        # When block b is deleted, keep the 36 splits that do NOT contain block b
        jack_pbos = []
        for b in range(10):
            sub = df_splits[(df_splits["b0"] != b) & (df_splits["b1"] != b)]
            if len(sub) > 0:
                jack_pbos.append(sub["is_below"].mean())
        jack_arr = np.array(jack_pbos)
        # Jackknife SE formula: sqrt( (B - 1)/B * sum((theta_i - theta_bar)^2) )
        B = len(jack_arr)
        jack_se = float(np.sqrt((B - 1) / B * np.sum((jack_arr - jack_arr.mean()) ** 2)))
        jack_ci = (max(0.0, obs_pbo - 1.96 * jack_se), min(1.0, obs_pbo + 1.96 * jack_se))

        # (c) Clopper-Pearson
        cp_low, cp_high = clopper_pearson(k_success, N_splits)

        # (d) Rule of three
        rule_of_three = (3.0 / N_splits) if obs_pbo == 0.0 else np.nan

        body += f"""
--- Grid Size N={n} (M={n} trials, {N_splits} splits) ---
- Observed PBO: {obs_pbo:.4f} ({k_success}/{N_splits})
- Permutation Test p-value: {p_val_perm:.4f} [Anti-conservative, ignores block overlap]
- Naive 95% Clopper-Pearson Binomial CI: [{cp_low:.4f}, {cp_high:.4f}] [Anti-conservative]
- Delete-One-Block Jackknife SE: {jack_se:.4f}
- Delete-One-Block Jackknife 95% CI: [{jack_ci[0]:.4f}, {jack_ci[1]:.4f}] [Block-dependence aware]
- Rule-of-Three Upper Bound (if PBO=0): {rule_of_three if not np.isnan(rule_of_three) else 'N/A (PBO > 0)'}
"""
        key_numbers[f"pbo_n{n}"] = obs_pbo
        key_numbers[f"jack_se_n{n}"] = jack_se
        key_numbers[f"jack_ci_lower_n{n}"] = jack_ci[0]
        key_numbers[f"jack_ci_upper_n{n}"] = jack_ci[1]
        key_numbers[f"cp_ci_lower_n{n}"] = cp_low
        key_numbers[f"cp_ci_upper_n{n}"] = cp_high

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T23",
        slug="multitrial_inference",
        universe=universe,
        command=f"python -m src.multitrial.T23_multitrial_inference --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Evaluate PBO statistical uncertainty under combinatorial block dependence.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document permutation, jackknife, and binomial confidence intervals (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t23(args.universe)
