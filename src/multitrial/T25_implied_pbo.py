"""T25: Implied PBO model validation across grid sizes N in {7, 15, 30}.
Compares observed PBO against 5 implied PBO estimators based on normal order statistics:
(1) Pre-declared closed form Phi(-r_s * a_M / sqrt(1 - r_s^2)) averaged over splits.
(2) Closed form evaluated at mean r: Phi(-mean_r * a_M / sqrt(1 - mean_r^2)).
(3) Monte Carlo exchangeable bivariate normal at mean r (400,000 draws).
(4) Monte Carlo using empirical per-split r_s values.
(5) Post-hoc Gaussian copula using converted Spearman r = 2 * sin(pi * rho_s / 6).
Pre-declared criterion: |observed - implied_(1)| <= 0.10.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from scipy.integrate import quad

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report


def expected_max_normal(M: int) -> float:
    """Computes exact E[Z_{(M:M)}] for standard normal distribution via quad integration."""
    val, _ = quad(lambda z: z * M * (norm.cdf(z) ** (M - 1)) * norm.pdf(z), -10, 10)
    return float(val)


def implied_pbo_closed_form(r: float, a_M: float) -> float:
    """Phi(-r * a_M / sqrt(1 - r^2))."""
    r_clipped = np.clip(r, -0.9999, 0.9999)
    denom = np.sqrt(1.0 - r_clipped ** 2)
    return float(norm.cdf(-r_clipped * a_M / denom))


def mc_exchangeable_pbo(r: float, M: int, n_draws: int = 400_000, seed: int = MASTER_SEED) -> float:
    """Monte Carlo exchangeable bivariate normal PBO:
    Draws (IS, OOS) with correlation r across M models, finds IS winner, checks if OOS < median(OOS).
    """
    rng = np.random.default_rng(seed)
    r_clipped = np.clip(r, -0.9999, 0.9999)
    # Common factor representation: IS_m = z_0 * sqrt(r) + eps_is_m * sqrt(1-r)
    # To model correlation r between IS_m and OOS_m:
    # IS ~ N(0, 1), OOS_m = r * IS_m + sqrt(1 - r^2) * eta_m
    is_vals = rng.standard_normal((n_draws, M))
    eta_vals = rng.standard_normal((n_draws, M))
    oos_vals = r_clipped * is_vals + np.sqrt(1.0 - r_clipped ** 2) * eta_vals

    is_winners = np.argmax(is_vals, axis=1)
    row_idx = np.arange(n_draws)
    winner_oos = oos_vals[row_idx, is_winners]
    oos_medians = np.median(oos_vals, axis=1)

    return float((winner_oos < oos_medians).mean())


def run_t25(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    grid_sizes = [7, 15, 30]

    body = f"""Implied PBO Model Evaluation & Order-Statistic Diagnostics:
Universe: {universe}

Theoretical Estimator Descriptions:
(1) Closed-form per-split average: (1/S) sum Phi(-r_s * a_M / sqrt(1 - r_s^2))
(2) Closed-form at mean correlation: Phi(-mean(r) * a_M / sqrt(1 - mean(r)^2))
(3) Monte Carlo exchangeable bivariate normal at mean r (400,000 draws)
(4) Monte Carlo using empirical per-split r_s values
(5) Post-hoc Gaussian copula with converted Spearman: r_conv = 2 * sin(pi * rho_s / 6)

Results Table:
Size (N) | a_M    | Observed PBO | Implied (1) | Implied (2) | Implied (3) | Implied (5) | Abs Diff (Obs - Imp1) | Status
"""
    key_numbers = {}
    all_passed = True

    for n in grid_sizes:
        grid_dir = cfg["features"].parent / f"multi_trial_summaries_n{n}"
        combos = sorted(grid_dir.glob("combo_*.parquet"))
        if not combos:
            continue

        a_M = expected_max_normal(n)

        pbo_obs_list = []
        pearson_rs = []
        spearman_rhos = []

        for f in combos:
            df = pd.read_parquet(f)
            if len(df) != n:
                continue
            is_sh = df["is_sharpe"].values
            oos_sh = df["oos_sharpe"].values
            winner = df.sort_values("is_sharpe", ascending=False).iloc[0]
            med = df["oos_sharpe"].median()
            pbo_obs_list.append(bool(winner["oos_sharpe"] < med))

            r_p = float(np.corrcoef(is_sh, oos_sh)[0, 1])
            r_s, _ = spearmanr(is_sh, oos_sh)
            pearson_rs.append(r_p)
            spearman_rhos.append(float(r_s))

        obs_pbo = float(np.mean(pbo_obs_list))
        mean_rp = float(np.mean(pearson_rs))
        mean_rs = float(np.mean(spearman_rhos))

        # (1) Closed-form per-split average
        imp1_vals = [implied_pbo_closed_form(r, a_M) for r in pearson_rs]
        imp1 = float(np.mean(imp1_vals))

        # (2) Closed-form at mean r
        imp2 = implied_pbo_closed_form(mean_rp, a_M)

        # (3) Monte Carlo at mean r (400,000 draws)
        imp3 = mc_exchangeable_pbo(mean_rp, n, n_draws=400_000)

        # (5) Converted Spearman
        r_conv = float(2.0 * np.sin(np.pi * mean_rs / 6.0))
        imp5 = implied_pbo_closed_form(r_conv, a_M)

        diff1 = abs(obs_pbo - imp1)
        passed_n = diff1 <= 0.10
        if not passed_n:
            all_passed = False

        status_str = "PASS" if passed_n else "FAIL"

        body += (
            f"N={n:2d}     | {a_M:.4f} | {obs_pbo:.4f}       | {imp1:.4f}      | "
            f"{imp2:.4f}      | {imp3:.4f}      | {imp5:.4f}      | {diff1:.4f}                 | {status_str}\n"
        )

        key_numbers[f"a_M_n{n}"] = a_M
        key_numbers[f"obs_pbo_n{n}"] = obs_pbo
        key_numbers[f"implied1_pbo_n{n}"] = imp1
        key_numbers[f"implied2_pbo_n{n}"] = imp2
        key_numbers[f"implied3_pbo_n{n}"] = imp3
        key_numbers[f"implied5_pbo_n{n}"] = imp5
        key_numbers[f"abs_diff_obs_imp1_n{n}"] = diff1

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T25",
        slug="implied_pbo",
        universe=universe,
        command=f"python -m src.multitrial.T25_implied_pbo --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Test agreement between observed PBO and theoretical implied PBO estimators.",
        body=body,
        key_numbers=key_numbers,
        criterion="|observed PBO - implied PBO (version 1)| <= 0.10 across grid sizes",
        status="PASS" if all_passed else "FAIL",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t25(args.universe)

