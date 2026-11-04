"""T12: Fold score permutation null distribution.
Permutes daily portfolio returns across dates (2,000 draws).
Computes null mean, quantiles, and empirical p-values.
Explicitly highlights that date permutation destroys all serial autocorrelation.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, EMBARGO_DAYS, MASTER_SEED
from src.reporting import save_report
from src.pipeline.validation import get_cpcv_splits
from src.pipeline.portfolio import build_weights, compute_daily_returns
from src.foldscore.T10_fold_score_summary import compute_fold_score


def run_t12(universe: str, n_perm: int = 2000) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    preds_path = cfg["predictions"]
    feat_path = cfg["features"]

    df_pred = pd.read_parquet(preds_path)
    df_feat = pd.read_parquet(feat_path, columns=["date", "ticker", "ret_fwd"])
    if len(df_pred) == len(df_feat) and (df_pred["date"].values == df_feat["date"].values).all() and (df_pred["ticker"].values == df_feat["ticker"].values).all():
        df = df_pred
        df["ret_fwd"] = df_feat["ret_fwd"].values
    else:
        df = pd.merge(df_pred, df_feat, on=["date", "ticker"])
    if not df["date"].is_monotonic_increasing:
        df = df.sort_values("date").reset_index(drop=True)

    df["w"] = build_weights(df)
    daily = compute_daily_returns(df).dropna()
    dates = daily.index
    pos_map = pd.Series(np.arange(len(dates)), index=dates)
    r = daily.values.astype("float64")
    T = len(r)

    embargo = pd.Timedelta(days=EMBARGO_DAYS)
    tr_masks = []
    te_masks = []
    for tr_idx, te_idx in get_cpcv_splits(df["date"], n_splits=20, embargo_days=EMBARGO_DAYS):
        te_dates = pd.Index(df["date"].iloc[te_idx].unique()).intersection(dates)
        min_te = te_dates.min()
        max_te = te_dates.max()
        m_te = (dates >= min_te) & (dates <= max_te)
        m_tr = (dates < min_te - embargo) | (dates > max_te + embargo)
        tr_masks.append(m_tr.values if hasattr(m_tr, "values") else m_tr)
        te_masks.append(m_te.values if hasattr(m_te, "values") else m_te)
        del tr_idx, te_idx

    TR = np.array(tr_masks, dtype="float64")  # shape: (20, T)
    TE = np.array(te_masks, dtype="float64")
    del df, df_pred, df_feat
    import gc
    gc.collect()

    ANN = np.sqrt(252)

    def calc_sharpes(ret_series, masks):
        n = masks.sum(axis=1)
        s1 = np.dot(masks, ret_series)
        s2 = np.dot(masks, ret_series ** 2)
        mean = s1 / n
        var = (s2 - n * (mean ** 2)) / (n - 1)
        return ANN * mean / (np.sqrt(np.maximum(var, 1e-12)))

    # Observed
    obs_is = calc_sharpes(r, TR)
    obs_oos = calc_sharpes(r, TE)
    obs_score, obs_corr = compute_fold_score(obs_is, obs_oos)

    # Permutations
    rng = np.random.default_rng(MASTER_SEED)
    null_scores = np.empty(n_perm, dtype="float64")
    null_corrs = np.empty(n_perm, dtype="float64")

    for i in range(n_perm):
        r_perm = rng.permutation(r)
        is_sh = calc_sharpes(r_perm, TR)
        oos_sh = calc_sharpes(r_perm, TE)
        s, c = compute_fold_score(is_sh, oos_sh)
        null_scores[i] = s
        null_corrs[i] = c

    null_mean = float(null_scores.mean())
    p05 = float(np.percentile(null_scores, 5))
    p50 = float(np.percentile(null_scores, 50))
    p95 = float(np.percentile(null_scores, 95))
    p_ge = float((null_scores >= obs_score).mean())
    p_le = float((null_scores <= obs_score).mean())
    mean_corr = float(null_corrs.mean())

    body = f"""Fold Score Permutation Null Distribution:
Universe: {universe} ({n_perm:,} date-shuffled permutations)

CRITICAL METHODOLOGICAL CAVEAT:
Permuting daily returns across dates completely destroys temporal serial dependence,
volatility clustering, and regime shifts. This null tests only whether the observed score
differs from an exchangeable-date reference, NOT whether it reflects model skill.

Results:
Observed Fold Score: {obs_score:.4f}
Observed IS/OOS Correlation: {obs_corr:.4f}

Permutation Null Statistics:
- Mean Null Score: {null_mean:.4f}
- Quantiles: p05={p05:.4f}, p50={p50:.4f}, p95={p95:.4f}
- Mean Null Correlation: {mean_corr:.4f}
- P(null >= obs): {p_ge:.4f}
- P(null <= obs): {p_le:.4f}
"""

    key_numbers = {
        "observed_fold_score": obs_score,
        "observed_corr": obs_corr,
        "null_mean_score": null_mean,
        "null_p05": p05,
        "null_p50": p50,
        "null_p95": p95,
        "p_val_ge_obs": p_ge,
        "p_val_le_obs": p_le,
        "null_mean_corr": mean_corr,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T12",
        slug="fold_null_permutation",
        universe=universe,
        command=f"python -m src.foldscore.T12_fold_null_permutation --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Evaluate fold score against a date-permutation null distribution.",
        body=body,
        key_numbers=key_numbers,
        criterion="Compute null statistics and document that permutation destroys serial dependence (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--n-perm", type=int, default=2000)
    args = parser.parse_args()
    run_t12(args.universe, n_perm=args.n_perm)
