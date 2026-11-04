"""Standardized reporting module for all verification tests and build steps.
Enforces the mandatory plain-text report format, SHA-256 provenance tracking,
log truncation at 300 KB, and exit code artifacts.
"""
import sys
import os
import hashlib
import shutil
import datetime
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import scipy
import sklearn
import pyarrow

from src.config import MASTER_SEED, get_universe_config, REPO_ROOT

MAX_REPORT_BYTES = 300 * 1024  # 300 KB limit before truncation

def sha256_file(path: Path) -> str:
    """Computes SHA-256 digest of a file; returns 'none' if file is missing.
    Uses size/mtime-keyed cache to avoid repeated multi-gigabyte re-hashing.
    """
    p = Path(path)
    if not p.exists() or p.is_dir():
        return "none"
    cache_file = REPO_ROOT / "data" / ".sha256_cache.json"
    cache = {}
    try:
        if cache_file.exists():
            import json
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        pass

    stat = p.stat()
    key = str(p.resolve())
    if key in cache:
        entry = cache[key]
        if entry.get("size") == stat.st_size and entry.get("mtime") == stat.st_mtime:
            return entry["hash"]

    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    h = hasher.hexdigest()

    cache[key] = {"size": stat.st_size, "mtime": stat.st_mtime, "hash": h}
    try:
        import json
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception:
        pass
    return h

def sha256_src_tree() -> str:
    """Computes deterministic composite SHA-256 digest across all .py files in src/."""
    src_dir = REPO_ROOT / "src"
    if not src_dir.exists():
        return "none"
    hasher = hashlib.sha256()
    for py_file in sorted(src_dir.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        hasher.update(rel.encode("utf-8"))
        try:
            hasher.update(py_file.read_bytes())
        except Exception:
            pass
    return hasher.hexdigest()

def get_git_commit() -> str:
    """Returns the current short or full git commit hash."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return commit[:16]
    except Exception:
        return "untracked"

def get_packages_str() -> str:
    """Returns standardized package versions string."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return (
        f"python={py_ver}, numpy={np.__version__}, pandas={pd.__version__}, "
        f"scipy={scipy.__version__}, scikit-learn={sklearn.__version__}, pyarrow={pyarrow.__version__}"
    )

def make_report(
    test_id: str,
    slug: str,
    universe: str,
    command: str,
    started_at: datetime.datetime,
    finished_at: datetime.datetime,
    purpose: str,
    body: str,
    key_numbers: Dict[str, Any],
    criterion: str,
    status: str,
    raw_snapshot_path: Optional[Path] = None,
    features_path: Optional[Path] = None,
) -> str:
    """Formats a test or build step into the standardized verification report text."""
    duration_sec = (finished_at - started_at).total_seconds()
    time_line = (
        f"STARTED: {started_at.isoformat()} / FINISHED: {finished_at.isoformat()} / "
        f"RUNTIME: {duration_sec:.2f}s"
    )

    # Hashes
    raw_hash = sha256_file(raw_snapshot_path)[:16] if raw_snapshot_path else "none"
    feat_hash = sha256_file(features_path)[:16] if features_path else "none"
    code_hash = sha256_src_tree()[:16]
    commit_hash = get_git_commit()

    hashes_line = (
        f"INPUT HASHES: raw_snapshot={raw_hash}  features={feat_hash}  "
        f"code={code_hash}  git_commit={commit_hash}"
    )

    packages_line = f"PACKAGES: {get_packages_str()}"

    key_num_lines = []
    for k, v in key_numbers.items():
        if isinstance(v, float):
            key_num_lines.append(f"{k} = {v:.6f}" if abs(v) < 1e4 else f"{k} = {v:.2e}")
        else:
            key_num_lines.append(f"{k} = {v}")
    key_num_block = "\n".join(key_num_lines) if key_num_lines else "none"

    report_lines = [
        f"TEST: {test_id} {slug}",
        f"UNIVERSE: {universe}",
        f"COMMAND: {command}",
        time_line,
        f"SEED: {MASTER_SEED}",
        hashes_line,
        packages_line,
        f"PURPOSE: {purpose}",
        "-" * 71,
        body.strip(),
        "-" * 71,
        "KEY NUMBERS:",
        key_num_block,
        f"PRE-DECLARED CRITERION: {criterion}",
        f"STATUS: {status}",
    ]
    return "\n".join(report_lines) + "\n"

def save_report(
    test_id: str,
    slug: str,
    universe: str,
    command: str,
    started_at: datetime.datetime,
    finished_at: datetime.datetime,
    purpose: str,
    body: str,
    key_numbers: Dict[str, Any],
    criterion: str,
    status: str,
    raw_snapshot_path: Optional[Path] = None,
    features_path: Optional[Path] = None,
) -> Path:
    """Saves the report and exit code to Output/<universe_dir>/<test_id>_<slug>.txt.
    For universe='shared', writes to Output/stellar/ and copies byte-identically to Output/stellar_etf/.
    Enforces the 300 KB truncation limit by directing overflow to a log file.
    """
    report_text = make_report(
        test_id=test_id,
        slug=slug,
        universe=universe,
        command=command,
        started_at=started_at,
        finished_at=finished_at,
        purpose=purpose,
        body=body,
        key_numbers=key_numbers,
        criterion=criterion,
        status=status,
        raw_snapshot_path=raw_snapshot_path,
        features_path=features_path,
    )

    filename = f"{test_id}_{slug}.txt"
    exitcode_filename = f"{test_id}_{slug}.exitcode"
    exit_val = 0 if status in ("PASS", "INFO") else 1

    target_dirs = []
    if universe == "stellar":
        target_dirs.append(Path("Output/stellar"))
    elif universe == "etf":
        target_dirs.append(Path("Output/stellar_etf"))
    elif universe == "shared":
        target_dirs.append(Path("Output/stellar"))
        target_dirs.append(Path("Output/stellar_etf"))
    else:
        raise ValueError(f"Unknown universe '{universe}' for saving report.")

    primary_path = None
    for out_dir in target_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = out_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        target_file = out_dir / filename
        target_exitcode = out_dir / exitcode_filename

        raw_bytes = report_text.encode("utf-8")
        if len(raw_bytes) > MAX_REPORT_BYTES:
            # Overflow handling
            log_file = logs_dir / f"{test_id}_{slug}.log"
            log_file.write_text(body, encoding="utf-8")
            truncated_body = (
                body[: 200 * 1024]
                + f"\n\n[... TRUNCATED DUE TO SIZE > 300 KB; FULL OUTPUT IN {log_file.as_posix()} ...]\n"
            )
            report_text = make_report(
                test_id=test_id,
                slug=slug,
                universe=universe,
                command=command,
                started_at=started_at,
                finished_at=finished_at,
                purpose=purpose,
                body=truncated_body,
                key_numbers=key_numbers,
                criterion=criterion,
                status=status,
                raw_snapshot_path=raw_snapshot_path,
                features_path=features_path,
            )

        target_file.write_text(report_text, encoding="utf-8")
        target_exitcode.write_text(str(exit_val) + "\n", encoding="utf-8")
        if primary_path is None:
            primary_path = target_file

    print(f"[{status}] Saved report to {primary_path}")
    return primary_path

