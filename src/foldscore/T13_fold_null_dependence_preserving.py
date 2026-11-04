"""T13: Dependence-preserving null distributions for fold scores.
Preserves serial autocorrelation and volatility clustering via:
(a) Circular time-shift null (offset uniform in [250, T-250], 2,000 draws).
(b) Stationary block bootstrap null (mean block length 21, 2,000 draws).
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


def run_t13(universe: str, n_draws: int = 2000) -> None:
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

    TR = np.array(tr_masks, dtype="float64")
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

    obs_is = calc_sharpes(r, TR)
    obs_oos = calc_sharpes(r, TE)
    obs_score, obs_corr = compute_fold_score(obs_is, obs_oos)

    rng = np.random.default_rng(MASTER_SEED)

    # (a) Circular Time-Shift
    shift_scores = np.empty(n_draws, dtype="float64")
    shift_corrs = np.empty(n_draws, dtype="float64")
    for i in range(n_draws):
        offset = rng.integers(250, T - 250)
        r_shift = np.roll(r, offset)
        s, c = compute_fold_score(calc_sharpes(r_shift, TR), calc_sharpes(r_shift, TE))
        shift_scores[i] = s
        shift_corrs[i] = c

    # (b) Stationary Block Bootstrap (mean block length = 21 trading days)
    p_block = 1.0 / 21.0
    sbb_scores = np.empty(n_draws, dtype="float64")
    sbb_corrs = np.empty(n_draws, dtype="float64")

    for i in range(n_draws):
        # Generate stationary bootstrap indices
        idx = np.empty(T, dtype=int)
        cur = rng.integers(0, T)
        for t in range(T):
            if rng.random() < p_block:
                cur = rng.integers(0, T)
            else:
                cur = (cur + 1) % T
            idx[t] = cur
        r_sbb = r[idx]
        s, c = compute_fold_score(calc_sharpes(r_sbb, TR), calc_sharpes(r_sbb, TE))
        sbb_scores[i] = s
        sbb_corrs[i] = c

    body = f"""Dependence-Preserving Null Distributions for Fold Scores:
Universe: {universe} ({T:,} trading days, {n_draws:,} resamples per method)
Observed Fold Score: {obs_score:.4f} (IS/OOS corr: {obs_corr:.4f})

(a) Circular Time-Shift Null (uniform offset in [250, T-250]):
- Mean Null Score: {shift_scores.mean():.4f} (corr: {shift_corrs.mean():.4f})
- Quantiles: p05={np.percentile(shift_scores, 5):.4f}, p50={np.percentile(shift_scores, 50):.4f}, p95={np.percentile(shift_scores, 95):.4f}
- P(null >= obs): {(shift_scores >= obs_score).mean():.4f}

(b) Stationary Block Bootstrap Null (mean block length 21 days):
- Mean Null Score: {sbb_scores.mean():.4f} (corr: {sbb_corrs.mean():.4f})
- Quantiles: p05={np.percentile(sbb_scores, 5):.4f}, p50={np.percentile(sbb_scores, 50):.4f}, p95={np.percentile(sbb_scores, 95):.4f}
- P(null >= obs): {(sbb_scores >= obs_score).mean():.4f}
"""

    key_numbers = {
        "observed_fold_score": obs_score,
        "shift_mean_score": float(shift_scores.mean()),
        "shift_p_ge_obs": float((shift_scores >= obs_score).mean()),
        "sbb_mean_score": float(sbb_scores.mean()),
        "sbb_p_ge_obs": float((sbb_scores >= obs_score).mean()),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T13",
        slug="fold_null_dependence_preserving",
        universe=universe,
        command=f"python -m src.foldscore.T13_fold_null_dependence_preserving --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Evaluate fold score against circular time-shift and stationary bootstrap nulls.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document dependence-preserving null score distributions and empirical p-values (INFO)",
        status="INFO",
        raw_snapshot_path=cfg["raw_snapshot"],
        features_path=feat_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    parser.add_argument("--n-draws", type=int, default=2000)
    args = parser.parse_args()
    run_t13(args.universe, n_draws=args.n_draws)
