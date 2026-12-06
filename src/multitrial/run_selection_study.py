"""Reproduce the validation-selection study from public benchmark inputs."""

import hashlib
import importlib.metadata
import json
import platform
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.figures.plot_selection_audit import plot_selection_audit
from src.multitrial.m4_selection_policy import evaluate_m4_policy
from src.multitrial.run_m4_replication import M4_PERIODS, run_m4_replication
from src.multitrial.run_selection_audit import run_selection_audit
from src.multitrial.selection_audit import AUDIT_SEED, BOOTSTRAP_DRAWS
from src.reporting import sha256_src_tree


def run_selection_study(tabrepo: Path, m4: Path, output: Path, *, stellar_data: Path | None = None) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh --selection-output directory. Already exists: {output}")
    required = [tabrepo, *(m4 / f"{frequency}-{part}.csv" for frequency in M4_PERIODS for part in ("train", "test"))]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing benchmark inputs:\n" + "\n".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # Publish only a complete set of reports, in one rename on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".selection-study-", dir=output.parent) as workspace:
        stage = Path(workspace) / "results"
        print("Auditing the published TabRepo configuration scores...", flush=True)
        run_selection_audit(stage / "tabrepo", tabrepo=tabrepo)
        print("Running the M4 calibration sample...", flush=True)
        run_m4_replication(m4, stage / "m4_pilot", series_per_frequency=100, require_full_sample=True)
        print("Running M4 on a disjoint set of series...", flush=True)
        pilot_sample = stage / "m4_pilot" / "sample.csv"
        evaluation_sample = stage / "m4" / "sample.csv"
        run_m4_replication(m4, stage / "m4", series_per_frequency=200, require_full_sample=True,
                           exclude_series=(pilot_sample,))
        print("Replicating with the same policy calibration on previously unused M4 series...", flush=True)
        run_m4_replication(m4, stage / "m4_holdout", series_per_frequency=50, require_full_sample=True,
                           exclude_series=(pilot_sample, evaluation_sample))
        pilot = pd.read_csv(stage / "m4_pilot" / "next_horizon_splits.csv", float_precision="round_trip")
        for cohort in ("m4", "m4_holdout"):
            cohort_dir = stage / cohort
            evaluation = pd.read_csv(cohort_dir / "next_horizon_splits.csv", float_precision="round_trip")
            policy = evaluate_m4_policy(pilot, evaluation)
            (cohort_dir / "policy.json").write_text(json.dumps(policy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if stellar_data is not None:
            print("Auditing the cached Stellar score grids...", flush=True)
            run_selection_audit(stage / "stellar", stellar_data=stellar_data)
        plot_selection_audit(stage / "tabrepo" / "summary.json", stage / "m4" / "summary.json",
                             stage / "rank_comparison.png")

        artifacts = {}
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    artifacts[path.relative_to(stage).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "source_tree_sha256": sha256_src_tree(),
            "runtime": {"python": platform.python_version(), "system": platform.system()},
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "matplotlib")},
            "sources": {
                "tabrepo": "https://tabrepo.s3.us-west-2.amazonaws.com/contexts/2023_11_14/configs.csv",
                "m4": "https://github.com/Mcompetitions/M4-methods/tree/master/Dataset",
            },
            "input_hashes": "See coverage in the source-specific summaries.",
            "audit_seed": AUDIT_SEED,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "wall_seconds": round(time.perf_counter() - started, 2),
            "artifact_sha256": artifacts,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Selection study complete. Results in {output}", flush=True)
