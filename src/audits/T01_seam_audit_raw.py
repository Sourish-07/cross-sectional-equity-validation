"""T01: Audit raw snapshot around 2017-11-10 -> next date vs a control day.
Quantifies return quantiles, extreme return shares, price ratio clustering, and volume ratios.
"""
import sys
import argparse
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import get_universe_config, SEAM_DATE
from src.reporting import save_report


def run_t01(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    raw_path = cfg["raw_snapshot"]

    df = pd.read_csv(raw_path, usecols=["date", "ticker", "close", "volume"], parse_dates=["date"])
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))

    if SEAM_DATE not in dates:
        raise ValueError(f"Seam date {SEAM_DATE.date()} not present in raw snapshot")

    seam_pos = dates.get_loc(SEAM_DATE)
    seam_d0 = dates[seam_pos]
    seam_d1 = dates[seam_pos + 1]

    # Control pair: 10 trading days later (normal market conditions)
    ctrl_d0 = dates[seam_pos + 40]
    ctrl_d1 = dates[seam_pos + 41]

    def pair_stats(d0, d1):
        p0 = df[df["date"] == d0].set_index("ticker")
        p1 = df[df["date"] == d1].set_index("ticker")
        common = p0.index.intersection(p1.index)
        c0 = p0.loc[common, "close"]
        c1 = p1.loc[common, "close"]
        v0 = p0.loc[common, "volume"]
        v1 = p1.loc[common, "volume"]
        ret = (c1 / c0 - 1.0)
        ratio = (c1 / c0)
        vol_ratio = (v1 / (v0 + 1.0))
        return {
            "n_common": len(common),
            "ret": ret,
            "ratio": ratio,
            "vol_ratio": vol_ratio,
        }

    s_res = pair_stats(seam_d0, seam_d1)
    c_res = pair_stats(ctrl_d0, ctrl_d1)

    s_ret = s_res["ret"]
    c_ret = c_res["ret"]

    s_share_10 = float((s_ret.abs() > 0.10).mean())
    s_share_30 = float((s_ret.abs() > 0.30).mean())
    s_share_50 = float((s_ret.abs() > 0.50).mean())
    s_share_75 = float((s_ret.abs() > 0.75).mean())

    c_share_10 = float((c_ret.abs() > 0.10).mean())
    c_share_30 = float((c_ret.abs() > 0.30).mean())
    c_share_50 = float((c_ret.abs() > 0.50).mean())
    c_share_75 = float((c_ret.abs() > 0.75).mean())

    body = f"""Raw Snapshot Seam Discontinuity Audit:
Seam Pair: {seam_d0.date()} -> {seam_d1.date()} ({s_res['n_common']} common tickers)
Control Pair: {ctrl_d0.date()} -> {ctrl_d1.date()} ({c_res['n_common']} common tickers)

Return Quantiles:
Seam:    p01={s_ret.quantile(0.01):.4f}, p05={s_ret.quantile(0.05):.4f}, p50={s_ret.quantile(0.50):.4f}, p95={s_ret.quantile(0.95):.4f}, p99={s_ret.quantile(0.99):.4f}
Control: p01={c_ret.quantile(0.01):.4f}, p05={c_ret.quantile(0.05):.4f}, p50={c_ret.quantile(0.50):.4f}, p95={c_ret.quantile(0.95):.4f}, p99={c_ret.quantile(0.99):.4f}

Share of Extreme Returns (|ret| > X):
|ret| > 10%: Seam = {s_share_10 * 100:.2f}%, Control = {c_share_10 * 100:.2f}%
|ret| > 30%: Seam = {s_share_30 * 100:.2f}%, Control = {c_share_30 * 100:.2f}%
|ret| > 50%: Seam = {s_share_50 * 100:.2f}%, Control = {c_share_50 * 100:.2f}%
|ret| > 75%: Seam = {s_share_75 * 100:.2f}%, Control = {c_share_75 * 100:.2f}%

Volume Ratios (v1 / v0):
Seam Median: {s_res['vol_ratio'].median():.2f}, IQR: [{s_res['vol_ratio'].quantile(0.25):.2f}, {s_res['vol_ratio'].quantile(0.75):.2f}]
Control Median: {c_res['vol_ratio'].median():.2f}, IQR: [{c_res['vol_ratio'].quantile(0.25):.2f}, {c_res['vol_ratio'].quantile(0.75):.2f}]
"""

    key_numbers = {
        "seam_share_gt_30pct": s_share_30,
        "control_share_gt_30pct": c_share_30,
        "seam_common_tickers": s_res["n_common"],
        "control_common_tickers": c_res["n_common"],
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T01",
        slug="seam_audit_raw",
        universe=universe,
        command=f"python -m src.audits.T01_seam_audit_raw --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Quantify anomalous return distributions and price splits at the 2017-11-10 raw seam.",
        body=body,
        key_numbers=key_numbers,
        criterion="Document return quantiles, extreme return shares, and volume dispersion (INFO)",
        status="INFO",
        raw_snapshot_path=raw_path,
        features_path=cfg["features"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], required=True)
    args = parser.parse_args()
    run_t01(args.universe)

