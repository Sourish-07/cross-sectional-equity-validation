"""Replay the historical T08 weight constraints using only saved predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import MAX_WEIGHT
from src.pipeline.portfolio import build_weights


def audit(path: Path) -> dict:
    predictions = pd.read_parquet(path, columns=["date", "pred"], engine="pyarrow")
    dates = predictions["date"]
    raw = predictions["pred"] - predictions.groupby("date")["pred"].transform("mean")
    raw /= raw.abs().groupby(dates).transform("sum") + 1e-12
    weights = build_weights(predictions)
    abs_daily_net = weights.groupby(dates).sum().abs()
    clip = raw.abs() > MAX_WEIGHT
    worst_date = abs_daily_net.idxmax()
    gross = weights.abs().groupby(dates).sum().max()
    with path.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "source_sha256": source_sha256,
        "rows": len(predictions),
        "trading_dates": len(abs_daily_net),
        "dates_with_clipping": int(dates[clip].nunique()),
        "max_abs_daily_net": float(abs_daily_net.max()),
        "worst_date": str(worst_date.date()),
        "unclipped_net_on_worst_date": float(raw[dates.eq(worst_date)].sum()),
        "clipped_positions_on_worst_date": int(clip[dates.eq(worst_date)].sum()),
        "max_gross": float(gross),
        "max_position": float(weights.abs().max()),
        "meets_t08_neutrality_threshold": bool(abs_daily_net.max() <= 1e-6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True,
                        help="Directory with data/<universe>/processed/predictions.parquet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {
        universe: audit(args.prediction_root / "data" / universe / "processed" / "predictions.parquet")
        for universe in ("stellar", "etf")
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
