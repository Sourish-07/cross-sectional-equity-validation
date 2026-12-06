"""Test dataset-level rank/policy disagreements on the UCR archive."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS, audit_selection


MATERIAL = 0.01
GRIDS = {
    "raw_ridge": (1.0, 0.01, 0.1, 10.0),
    "spectral_ridge": (1.0, 0.01, 0.1, 10.0),
    "euclidean_knn": (1, 3, 5, 9),
    "summary_extra_trees": (1, 2, 4, 8),
}
SOURCE_PREFIXES = {
    "Wiimote": ("AllGestureWiimote", "PickupGestureWiimote", "ShakeGestureWiimote"),
    "Cricket": ("Cricket",), "HandRadiographs": ("DistalPhalanx", "MiddlePhalanx", "ProximalPhalanx", "Phalanges"),
    "Dodger": ("DodgerLoop",), "EOG": ("EOG",), "Faces": ("FaceAll", "FaceFour", "FacesUCR"),
    "Ford": ("Ford",), "Freezer": ("Freezer",), "GestureMidAir": ("GestureMidAir",),
    "GesturePebble": ("GesturePebble",), "GunPoint": ("GunPoint",), "InsectEPG": ("InsectEPG",),
    "HouseholdAppliances": ("LargeKitchenAppliances", "SmallKitchenAppliances", "RefrigerationDevices", "ScreenType", "ElectricDevices"),
    "Lightning": ("Lightning",), "MixedShapes": ("MixedShapes",), "FetalECG": ("NonInvasiveFetalECG",),
    "Pig": ("PigAirway", "PigArt", "PigCVP"), "Semg": ("SemgHand",), "RobotSurface": ("SonyAIBORobotSurface",),
    "ToeSegmentation": ("ToeSegmentation",), "UWave": ("UWave",), "WordShapes": ("FiftyWords", "WordSynonyms"),
    "Worms": ("Worms",),
}
# Known name overlap with the previous evaluation, even where equality of
# individual records is uncertain. Public archive subjects are not always known.
OVERLAP_EXCLUSIONS = {"Car", "Phoneme", "Wine"}
SYNTHETIC_EXCLUSIONS = {"BME", "CBF", "ShapeletSim", "SmoothSubspace", "SyntheticControl", "Trace", "TwoPatterns", "UMD"}


def source_group(name: str) -> str:
    return next((group for group, prefixes in SOURCE_PREFIXES.items() if name.startswith(prefixes)), name)


def load_ts(path: Path, partition: str) -> tuple[np.ndarray, np.ndarray]:
    with ZipFile(path) as archive:
        matches = [name for name in archive.namelist() if name.lower().endswith(f"_{partition.lower()}.ts")]
        if len(matches) != 1:
            raise ValueError(f"Expected one {partition} .ts file in {path.name}")
        lines = archive.read(matches[0]).decode("utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
    xs, ys = [], []
    for line in lines[start + 1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        values, label = line.strip().rsplit(":", 1)
        xs.append([float(x) if x.strip() != "?" else np.nan for x in values.split(",")])
        ys.append(label.strip())
    return np.asarray(xs, dtype=np.float64), np.asarray(ys)


def representations(x: np.ndarray) -> dict[str, np.ndarray]:
    scale = x.std(axis=1, keepdims=True)
    z = (x - x.mean(axis=1, keepdims=True)) / np.where(scale > 0, scale, 1)
    samples = np.linspace(0, z.shape[1] - 1, min(128, z.shape[1])).astype(int)
    raw = z[:, samples]
    spectrum = np.abs(np.fft.rfft(z, axis=1))[:, 1:65] / np.sqrt(z.shape[1])
    windows = np.array_split(z, min(16, z.shape[1]), axis=1)
    summaries = np.column_stack([f(window, axis=1) for window in windows for f in (np.mean, np.std, np.min, np.max)])
    return {"raw_ridge": raw, "spectral_ridge": np.log1p(spectrum),
            "euclidean_knn": raw, "summary_extra_trees": summaries}


def prepare_task(name: str, path: Path):
    if name in OVERLAP_EXCLUSIONS or name in SYNTHETIC_EXCLUSIONS:
        return None, "Known name overlap or simulated task"
    x, y = load_ts(path, "train")
    test, target = load_ts(path, "test")
    if not (24 <= len(x) <= 2500 and 24 <= len(test) <= 6000 and 8 <= x.shape[1] <= 2048):
        return None, "Outside fixed size limits"
    if not np.isfinite(x).all() or not np.isfinite(test).all():
        return None, "Nonfinite input series"
    classes, counts = np.unique(y, return_counts=True)
    if counts.min() < 4 or not set(target) <= set(classes):
        return None, "Sparse class or unseen test label"
    groups = pd.util.hash_pandas_object(pd.DataFrame(x + 0.0), index=False).to_numpy()
    test_groups = pd.util.hash_pandas_object(pd.DataFrame(test + 0.0), index=False).to_numpy()
    if np.intersect1d(groups, test_groups).size:
        return None, "Exact series overlap between official train and test"
    splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=AUDIT_SEED).split(x, y, groups))
    if any(not np.array_equal(np.unique(y[train]), classes) or not np.array_equal(np.unique(y[val]), classes)
           for train, val in splits):
        return None, "Grouped fold lacks a class"
    return (x, y, test, target, splits), None


def score_task(name: str, path: Path) -> tuple[list[dict], str | None]:
    prepared, reason = prepare_task(name, path)
    if prepared is None:
        return [], reason
    x, y, test, target, splits = prepared
    development, heldout = representations(x), representations(test)
    rows = []
    for fold, (train, val) in enumerate(splits):
        for family, values in GRIDS.items():
            features = development[family]
            for index, value in enumerate(values):
                if family.endswith("_ridge"):
                    model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=value))
                elif family == "euclidean_knn":
                    model = KNeighborsClassifier(n_neighbors=value)
                else:
                    model = ExtraTreesClassifier(n_estimators=48, min_samples_leaf=value,
                                                 random_state=AUDIT_SEED + fold, n_jobs=1)
                model.fit(features[train], y[train])
                rows.append(dict(
                    dataset=name, split=fold, family=family, candidate=f"{family}_{index}", default=index == 0,
                    validation=float(np.mean(model.predict(features[val]) == y[val])),
                    test=float(np.mean(model.predict(heldout[family]) == target)),
                ))
    return rows, None


def summarize_ucr(scores: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows = audit_selection(scores)
    rows["favorable"] = rows["winner_test"].gt(rows["test_median"])
    tasks = rows.groupby("dataset")[["favorable", "total_gain"]].mean()
    tasks["source_group"] = tasks.index.map(source_group)
    tasks["clear"] = tasks["favorable"].gt(0.5)
    tasks["material_loss"] = tasks["total_gain"].le(-MATERIAL + 1e-12)
    tasks["reversal"] = tasks["clear"] & tasks["material_loss"]
    cluster = tasks.groupby("source_group")[["clear", "reversal"]].sum().to_numpy()
    rng = np.random.default_rng(AUDIT_SEED)
    draws = cluster[rng.integers(len(cluster), size=(BOOTSTRAP_DRAWS, len(cluster)))].sum(axis=1)
    draws = draws[draws[:, 0] > 0]
    interval = np.quantile(draws[:, 1] / draws[:, 0], [0.025, 0.975]).tolist() if len(draws) else None
    clear = int(tasks["clear"].sum())
    reversals = int(tasks["reversal"].sum())
    rate = reversals / clear if clear else None
    return {
        "datasets": len(tasks), "source_groups": len(cluster), "clears": clear,
        "reversals": reversals, "rate": rate, "source_bootstrap_95": interval,
        "passes_gate": bool(len(cluster) >= 45 and rate is not None and rate >= 0.15
                            and interval is not None and interval[0] > 0.10),
        "strictly_above_median_split_decisions": int(rows["favorable"].sum()),
        "strictly_above_median_split_losses": int((rows["favorable"] & rows["total_gain"].lt(-1e-12)).sum()),
        "full_search_mean_gain_tasks": int(tasks["total_gain"].gt(1e-12).sum()),
        "any_loss_reversals": int((tasks["clear"] & tasks["total_gain"].lt(-1e-12)).sum()),
        "mean_gain_among_material_reversals": (
            float(tasks.loc[tasks["reversal"], "total_gain"].mean()) if reversals else None
        ),
    }, tasks.reset_index()


def run(inputs: Path, output: Path) -> None:
    cohort = json.loads((inputs / "cohort.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "cohort": cohort, "models_default_first": GRIDS, "source_groups": SOURCE_PREFIXES,
        "known_overlap_exclusions": sorted(OVERLAP_EXCLUSIONS), "synthetic_exclusions": sorted(SYNTHETIC_EXCLUSIONS),
        "limits": "24-2500 official training rows, 24-6000 test rows, 8-2048 samples per series",
        "selection": "3 grouped validation folds inside official train; ties prefer default, then lexical ID",
        "metric": "Accuracy on the official test partition",
        "primary": "Test accuracy loss >=1 percentage point, averaged across the three fits, conditional on strictly favorable test rank for at least two fits.",
        "gate": "At least 45 known source groups, reversal rate >=15%, 95% source-group bootstrap lower bound >10%",
        "seed": AUDIT_SEED,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    def process(name):
        path = inputs / f"{name}.zip"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows, reason = score_task(name, path)
        return name, digest, rows, reason

    rows, exclusions, hashes = [], {}, {}
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as pool:
        for name, digest, scored, reason in pool.map(process, cohort):
            hashes[name] = digest
            rows.extend(scored)
            if reason:
                exclusions[name] = reason
            print(f"{name}: {reason or 'scored'}", flush=True)
    scores = pd.DataFrame(rows)
    summary, tasks = summarize_ucr(scores)
    scores.to_parquet(output / "scores.parquet", index=False)
    tasks.to_csv(output / "dataset_decisions.csv", index=False)
    summary.update({"excluded_datasets": exclusions, "input_sha256": hashes})
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
