"""Evaluate fixed tuning rules on new products and later M5 forecast origins."""

import argparse
import hashlib
import importlib.metadata
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.multitrial.m5_forecasts import DEFAULTS, FAMILIES, HORIZON, SETTINGS, forecast_at_origin, squared_error_scale
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS, TOLERANCE, coverage_cutoff
from src.source_hash import sha256_src_tree


CALIBRATION = tuple(range(1577, 1718, HORIZON))
EVALUATION = tuple(range(1773, 1914, HORIZON))
EARLIEST_ORIGIN = CALIBRATION[0] - 4 * HORIZON
METADATA = ["id", "item_id", "store_id", "cat_id"]
CALIBRATION_PRODUCTS = 40
EVALUATION_PRODUCTS = 80
PRIMARY = "paired_diagnostic_gain"
BASELINE = "rolling_validation"


def load_panel(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    columns = [f"d_{day}" for day in range(1, EVALUATION[-1] + HORIZON + 1)]
    frame = pd.read_csv(path, usecols=METADATA + columns, dtype={key: np.float32 for key in columns})
    if len(frame) != 30490 or frame["id"].duplicated().any() or frame[METADATA].isna().any().any():
        raise ValueError("Expected the official M5 bottom-level panel with 30,490 distinct item-store series")
    frame = frame.sort_values("id").reset_index(drop=True)
    history = frame[columns[:EARLIEST_ORIGIN]].to_numpy()
    active = squared_error_scale(history) > 0
    ids = frame.loc[active, ["item_id", "cat_id"]].drop_duplicates()
    rng = np.random.default_rng(AUDIT_SEED)
    cohorts = {}
    for _, group in ids.groupby("cat_id", sort=True):
        products = np.sort(group["item_id"].to_numpy())
        count = CALIBRATION_PRODUCTS + EVALUATION_PRODUCTS
        chosen = rng.choice(products, size=count, replace=False)
        cohorts.update(dict.fromkeys(chosen[:CALIBRATION_PRODUCTS], "calibration"))
        cohorts.update(dict.fromkeys(chosen[CALIBRATION_PRODUCTS:], "evaluation"))
    chosen_rows = active & frame["item_id"].isin(cohorts)
    meta = frame.loc[chosen_rows, METADATA].reset_index(drop=True)
    meta["cohort"] = meta["item_id"].map(cohorts)
    return meta, frame.loc[chosen_rows, columns].to_numpy(dtype=np.float64)


def candidate_decisions(losses: dict[int, np.ndarray], origins: tuple[int, ...], meta: pd.DataFrame) -> pd.DataFrame:
    """Rank earlier-selected candidates on a distinct diagnostic block."""
    indices = np.arange(len(meta))
    order = np.r_[DEFAULTS, np.setdiff1d(np.arange(len(FAMILIES)), DEFAULTS)]
    records = []
    for origin in origins:
        preceding = np.stack([losses[origin - i * HORIZON] for i in (4, 3, 2, 1)])
        diagnostic = preceding[-1]
        ordered = preceding[..., order]
        chosen = order[ordered[:-1].mean(axis=0).argmin(axis=1)]
        rolling = order[ordered.mean(axis=0).argmin(axis=1)]
        default = DEFAULTS[np.searchsorted(DEFAULTS, chosen, side="right") - 1]
        selected_loss = diagnostic[indices, chosen]
        difference = diagnostic - selected_loss[:, None]
        rank = (difference < 0) + 0.5 * (difference == 0)
        same_family = FAMILIES[chosen, None] == FAMILIES[None, :]
        future = losses[origin]
        future_difference = future - future[indices, chosen, None]
        future_rank = (future_difference < 0) + 0.5 * (future_difference == 0)
        # Exploratory same-block diagnostic. Neither of these ranks is a policy input.
        future_rank[indices, default] = 0
        records.append(meta.assign(
            origin=origin,
            selected_candidate=chosen,
            selected_family=FAMILIES[chosen],
            rolling_validation_candidate=rolling,
            changed=chosen != default,
            pooled_rank=rank.mean(axis=1),
            within_family_rank=(rank * same_family).sum(axis=1) / same_family.sum(axis=1),
            paired_diagnostic_gain=diagnostic[indices, default] - selected_loss,
            tuned_loss=future[indices, chosen],
            default_loss=future[indices, default],
            rolling_validation_loss=future[indices, rolling],
            observed_pooled_rank_without_default=future_rank.sum(axis=1) / (len(FAMILIES) - 1),
            observed_family_rank_without_default=(future_rank * same_family).sum(axis=1) / (same_family.sum(axis=1) - 1),
        ))
    return pd.concat(records, ignore_index=True)


def assess_policies(calibration: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    if set(calibration["item_id"]) & set(evaluation["item_id"]) or calibration["origin"].max() >= evaluation["origin"].min():
        raise ValueError("Calibration requires separate products and earlier origins")
    prior = calibration.loc[calibration["changed"]]
    if prior.empty:
        raise ValueError("No changed configurations in the calibration set")
    evaluation = evaluation.copy()
    thresholds = {}
    loss_columns = {
        BASELINE: "rolling_validation_loss",
        "always_keep": "tuned_loss",
        "always_default": "default_loss",
    }
    for name, direction in (("pooled_rank", -1), ("within_family_rank", -1), (PRIMARY, 1)):
        cutoff, tie_probability = coverage_cutoff(direction * prior[name].to_numpy(), 0.5)
        thresholds[name] = {"direction": direction, "cutoff": direction * cutoff, "tie_probability": tie_probability}
        signed_score = direction * evaluation[name]
        retention = signed_score.gt(cutoff) + tie_probability * signed_score.eq(cutoff)
        evaluation[f"{name}_retention"] = retention
        loss_columns[name] = f"{name}_loss"
        evaluation[loss_columns[name]] = evaluation["default_loss"] + retention * (
            evaluation["tuned_loss"] - evaluation["default_loss"]
        )
    evaluation["primary_improvement"] = evaluation[loss_columns[BASELINE]] - evaluation[loss_columns[PRIMARY]]
    grouped = evaluation.groupby(["cat_id", "item_id"], sort=True)["primary_improvement"].agg(["sum", "size"])
    rng = np.random.default_rng(AUDIT_SEED)
    totals = np.zeros((BOOTSTRAP_DRAWS, 2))
    for _, stratum in grouped.groupby(level="cat_id", sort=True):
        sample = rng.integers(len(stratum), size=(BOOTSTRAP_DRAWS, len(stratum)))
        totals += stratum.to_numpy()[sample].sum(axis=1)
    interval = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()
    mean_loss = {name: float(evaluation[col].mean()) for name, col in loss_columns.items()}
    effect = mean_loss[BASELINE] - mean_loss[PRIMARY]
    relative = effect / mean_loss[BASELINE] if mean_loss[BASELINE] > 0 else 0.0
    by_origin = evaluation.groupby("origin")["primary_improvement"].mean().to_dict()
    summary = {
        "thresholds": thresholds,
        "products": int(evaluation["item_id"].nunique()),
        "series": int(evaluation["id"].nunique()),
        "decisions": len(evaluation),
        "changed_decisions": int(evaluation["changed"].sum()),
        "mean_rmsse": mean_loss,
        "retention_on_changed_decisions": {
            name: float(evaluation.loc[evaluation["changed"], f"{name}_retention"].mean())
            for name in thresholds
        } if evaluation["changed"].any() else {},
        "primary": {
            "baseline": BASELINE,
            "candidate": PRIMARY,
            "mean_rmsse_reduction": effect,
            "relative_reduction": relative,
            "product_bootstrap_95": interval,
            "mean_reduction_by_origin": by_origin,
            "passes_threshold": bool(relative >= 0.01 and interval[0] > 0 and sum(x > 0 for x in by_origin.values()) >= 4),
        },
    }
    return summary, evaluation


def run_m5_selection(path: Path, output: Path) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh result directory. Already exists: {output}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing M5 sales_train_evaluation.csv: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    protocol = {
        "dataset": "https://doi.org/10.5281/zenodo.10203108",
        "sample_seed": AUDIT_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_unit": "product, stratified by category, conditional on fixed stores and origins",
        "calibration_origins": CALIBRATION,
        "evaluation_origins": EVALUATION,
        "origin_definition": "Last observed day. Target is the following 28 days.",
        "products_per_category": {"calibration": CALIBRATION_PRODUCTS, "evaluation": EVALUATION_PRODUCTS},
        "eligibility": f"Positive RMSSE scale by day {EARLIEST_ORIGIN}; keep every eligible item-store series of sampled items.",
        "family_candidates_default_first": SETTINGS,
        "forecast_inputs": "Past unit sales. Pooled ridge fits jointly across both cohorts' available histories at each origin.",
        "metric": "Mean bottom-level RMSSE, uniform across eligible item-store series and origins.",
        "selection": "Mean RMSSE over the oldest three of four preceding blocks, with the last block reserved for diagnosis.",
        "primary_baseline": "Lowest mean RMSSE on all four preceding blocks using the identical candidate forecasts.",
        "calibration": "Each diagnostic rule targets 50% retention on changed configurations, with expected loss at ties.",
        "primary": f"{PRIMARY} versus {BASELINE}",
        "success": "At least 1% relative mean RMSSE reduction, positive lower bound of paired product-bootstrap 95% interval, positive mean on at least four of six final origins.",
    }
    with tempfile.TemporaryDirectory(prefix=".m5-selection-", dir=output.parent) as workspace:
        stage = Path(workspace) / "result"
        stage.mkdir()
        (stage / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        meta, sales = load_panel(path)
        prior_mask = meta["cohort"].eq("calibration").to_numpy()
        origins = sorted({origin - offset * HORIZON for origin in (*CALIBRATION, *EVALUATION)
                          for offset in range(5)})
        losses = {}
        with threadpool_limits(limits=2):
            for origin in origins:
                print(f"Scoring M5 forecast origin d_{origin}", flush=True)
                past = sales[:, :origin]
                forecasts = forecast_at_origin(past)
                observed = sales[:, origin:origin + HORIZON]
                scale = squared_error_scale(past)
                losses[origin] = np.sqrt(np.square(forecasts - observed[:, None, :]).mean(axis=2) / scale[:, None])
        calibration = candidate_decisions({key: loss[prior_mask] for key, loss in losses.items()},
                                          CALIBRATION, meta.loc[prior_mask].reset_index(drop=True))
        evaluation = candidate_decisions({key: loss[~prior_mask] for key, loss in losses.items()},
                                         EVALUATION, meta.loc[~prior_mask].reset_index(drop=True))
        report, decisions = assess_policies(calibration, evaluation)
        changed = decisions.loc[decisions["changed"]]
        gain = changed["default_loss"] - changed["tuned_loss"]
        positive = gain > TOLERANCE
        favorable = changed["observed_pooled_rank_without_default"].lt(0.5)
        report["exploratory_same_block"] = {
            "changed_decisions": len(changed),
            "favorable_pooled": int(favorable.sum()),
            "favorable_pooled_and_negative_gain": int((favorable & gain.lt(-TOLERANCE)).sum()),
            "auroc_without_default": {
                name: float(roc_auc_score(positive, -changed[column]))
                for name, column in (
                    ("pooled", "observed_pooled_rank_without_default"),
                    ("within_family", "observed_family_rank_without_default"),
                )
            } if positive.nunique() == 2 else {},
        }
        # Export the selection-window and final scores for independent audit scoring.
        panel = meta.loc[~prior_mask].reset_index(drop=True)
        index = np.repeat(np.arange(len(panel)), len(FAMILIES))
        grid = panel.iloc[index][["id", "item_id"]].rename(columns={"id": "dataset", "item_id": "cluster"})
        grid = grid.assign(
            family=np.tile(FAMILIES, len(panel)),
            candidate=np.tile([f"{i:03d}" for i in range(len(FAMILIES))], len(panel)),
            default=np.tile(np.isin(np.arange(len(FAMILIES)), DEFAULTS), len(panel)),
        )
        score_blocks = []
        for origin in EVALUATION:
            selection_losses = np.stack([losses[origin - step * HORIZON][~prior_mask] for step in (4, 3, 2)])
            score_blocks.append(grid.assign(
                split=origin, validation=-selection_losses.mean(axis=0).ravel(),
                test=-losses[origin][~prior_mask].ravel(),
            ))
        pd.concat(score_blocks, ignore_index=True).to_parquet(stage / "candidate_scores.parquet", index=False)
        meta.to_csv(stage / "panel.csv", index=False)
        calibration.to_parquet(stage / "calibration.parquet", index=False)
        decisions.to_parquet(stage / "evaluation.parquet", index=False)
        with path.open("rb") as stream:
            report["input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        report["source_tree_sha256"] = sha256_src_tree()
        report["protocol_sha256"] = hashlib.sha256((stage / "protocol.json").read_bytes()).hexdigest()
        report["packages"] = {package: importlib.metadata.version(package)
                              for package in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")}
        report["wall_seconds"] = round(time.perf_counter() - started, 2)
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"M5 selection audit complete. Results in {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_m5_selection(args.input, args.output)


if __name__ == "__main__":
    main()
