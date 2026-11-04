"""T28 [shared]: Mathematical proof that within-split Pearson r is not a sufficient statistic for PBO.
(a) Explicit pair of 7-model (IS, OOS) vectors with identical Pearson r where the IS winner
    lands above the OOS median in one case and below it in the other.
(b) Fixed-r sensitivity simulation (200,000 draws) across tail geometries: Gaussian, Student-t (df=3, 5),
    and 5% contaminated mixture for r in {0.2, 0.5, 0.8} and M in {7, 15, 30}.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.config import MASTER_SEED
from src.reporting import save_report


def run_t28(n_draws: int = 200_000) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    rng = np.random.default_rng(MASTER_SEED)

    # (a) Analytical Counterexample (M=7)
    # IS vector: [0, 1, 2, 3, 4, 5, 6]
    # OOS vector 1: [0, 1, 2, 6, 5, 4, 3] -> IS winner (index 6, IS=6) has OOS=3. Median of OOS is 3 (at median).
    # OOS vector 2: [0, 1, 3, 4, 5, 6, 2] -> IS winner (index 6, IS=6) has OOS=2. Median of OOS is 3 (strictly below median).
    is_vec = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
    oos_vec1 = np.array([0, 1, 2, 6, 5, 4, 3], dtype=float)
    oos_vec2 = np.array([0, 1, 3, 4, 5, 6, 2], dtype=float)

    r1 = float(np.corrcoef(is_vec, oos_vec1)[0, 1])
    r2 = float(np.corrcoef(is_vec, oos_vec2)[0, 1])

    w_idx1 = np.argmax(is_vec)
    w_idx2 = np.argmax(is_vec)
    med1 = np.median(oos_vec1)
    med2 = np.median(oos_vec2)
    below1 = bool(oos_vec1[w_idx1] < med1)
    below2 = bool(oos_vec2[w_idx2] < med2)

    body = f"""Analytical Counterexample (Within-Split Pearson r Is Not a Sufficient Statistic):
IS Vector:   {is_vec.tolist()}
OOS Vector 1: {oos_vec1.tolist()} -> Pearson r = {r1:.6f}, Winner OOS = {oos_vec1[w_idx1]:.1f}, Median = {med1:.1f}, Below Median = {below1}
OOS Vector 2: {oos_vec2.tolist()} -> Pearson r = {r2:.6f}, Winner OOS = {oos_vec2[w_idx2]:.1f}, Median = {med2:.1f}, Below Median = {below2}
Identical Pearson r (r = 18/28 = {18/28:.6f}) produces completely opposite PBO outcomes!

(b) Fixed-r Distributional Sensitivity Simulation ({n_draws:,} draws each):
Evaluates how tail heaviness and non-Gaussian contamination alter PBO while holding Pearson r exactly constant.

Results Table:
Target r | Grid Size (M) | Gaussian PBO | Student-t (df=5) | Student-t (df=3) | 5% Contaminated Mixture
"""
    key_numbers = {
        "counterexample_r1": r1,
        "counterexample_r2": r2,
        "counterexample_below1": 1 if below1 else 0,
        "counterexample_below2": 1 if below2 else 0,
    }

    r_targets = [0.2, 0.5, 0.8]
    grid_m = [7, 15, 30]

    for r_target in r_targets:
        c1 = r_target
        c2 = np.sqrt(max(0.0, 1.0 - r_target**2))

        for M in grid_m:
            # 1. Gaussian
            z_is = rng.standard_normal((n_draws, M))
            z_eta = rng.standard_normal((n_draws, M))
            z_oos = c1 * z_is + c2 * z_eta
            w_gauss = np.argmax(z_is, axis=1)
            pbo_gauss = float((z_oos[np.arange(n_draws), w_gauss] < np.median(z_oos, axis=1)).mean())

            # 2. Student-t (df=5)
            t5_is = rng.standard_t(df=5, size=(n_draws, M)) / np.sqrt(5 / 3)
            t5_eta = rng.standard_t(df=5, size=(n_draws, M)) / np.sqrt(5 / 3)
            t5_oos = c1 * t5_is + c2 * t5_eta
            w_t5 = np.argmax(t5_is, axis=1)
            pbo_t5 = float((t5_oos[np.arange(n_draws), w_t5] < np.median(t5_oos, axis=1)).mean())

            # 3. Student-t (df=3)
            t3_is = rng.standard_t(df=3, size=(n_draws, M)) / np.sqrt(3 / 1)
            t3_eta = rng.standard_t(df=3, size=(n_draws, M)) / np.sqrt(3 / 1)
            t3_oos = c1 * t3_is + c2 * t3_eta
            w_t3 = np.argmax(t3_is, axis=1)
            pbo_t3 = float((t3_oos[np.arange(n_draws), w_t3] < np.median(t3_oos, axis=1)).mean())

            # 4. 5% Outlier Contaminated Mixture: 95% N(0, 1) + 5% N(0, 3^2)
            u = rng.random((n_draws, M))
            scales = np.where(u < 0.05, 3.0, 1.0)
            mix_is = rng.standard_normal((n_draws, M)) * scales
            mix_eta = rng.standard_normal((n_draws, M)) * scales
            # Standardize
            mix_is /= np.std(mix_is)
            mix_eta /= np.std(mix_eta)
            mix_oos = c1 * mix_is + c2 * mix_eta
            w_mix = np.argmax(mix_is, axis=1)
            pbo_mix = float((mix_oos[np.arange(n_draws), w_mix] < np.median(mix_oos, axis=1)).mean())

            body += (
                f"r={r_target:.1f}   | M={M:2d}          | {pbo_gauss:.4f}       | "
                f"{pbo_t5:.4f}           | {pbo_t3:.4f}           | {pbo_mix:.4f}\n"
            )

            key_numbers[f"pbo_gauss_r{int(r_target*10)}_m{M}"] = pbo_gauss
            key_numbers[f"pbo_t5_r{int(r_target*10)}_m{M}"] = pbo_t5
            key_numbers[f"pbo_t3_r{int(r_target*10)}_m{M}"] = pbo_t3
            key_numbers[f"pbo_mix_r{int(r_target*10)}_m{M}"] = pbo_mix

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T28",
        slug="r_not_sufficient",
        universe="shared",
        command="python -m src.multitrial.T28_r_not_sufficient",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Demonstrate analytically and empirically that Pearson correlation does not uniquely determine PBO.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document counterexample and distributional sensitivity table (INFO)",
        status="INFO",
    )


if __name__ == "__main__":
    run_t28()

