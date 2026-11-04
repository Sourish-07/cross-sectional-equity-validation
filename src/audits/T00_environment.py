"""T00 [shared]: Environment and provenance audit (OS, CPU, RAM, versions, git commit, SHA-256 digests).
"""
import sys
import os
import shutil
import psutil
import datetime
import argparse
from pathlib import Path

from src.config import MASTER_SEED, UNIVERSES, REPO_ROOT
from src.reporting import save_report, sha256_file, sha256_src_tree, get_git_commit, get_packages_str


def run_t00() -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    ram = psutil.virtual_memory()
    disk = shutil.disk_usage(REPO_ROOT)

    # Hashes of snapshots and features
    hashes = {}
    for uname, ucfg in UNIVERSES.items():
        hashes[f"{uname}_raw"] = sha256_file(ucfg["raw_snapshot"])
        hashes[f"{uname}_features"] = sha256_file(ucfg["features"])

    body = f"""Environment & Hardware Provenance:
Operating System: {sys.platform} (Windows {os.name})
CPU Cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count(logical=True)} logical
Host RAM: Total {ram.total / 1024**3:.2f} GB, Available {ram.available / 1024**3:.2f} GB
Disk Space: Total {disk.total / 1024**3:.2f} GB, Free {disk.free / 1024**3:.2f} GB

Software & Dependencies:
{get_packages_str()}

Git Provenance:
Commit: {get_git_commit()}
Source Tree (src/) SHA-256: {sha256_src_tree()}

Dataset Artifact SHA-256 Digests:
Stellar Raw: {hashes['stellar_raw']}
Stellar Features: {hashes['stellar_features']}
ETF Raw: {hashes['etf_raw']}
ETF Features: {hashes['etf_features']}
"""

    key_numbers = {
        "total_ram_gb": round(ram.total / 1024**3, 2),
        "available_ram_gb": round(ram.available / 1024**3, 2),
        "free_disk_gb": round(disk.free / 1024**3, 2),
        "cpu_count": psutil.cpu_count(logical=True),
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T00",
        slug="environment",
        universe="shared",
        command="python -m src.audits.T00_environment",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Record exact hardware, software environment, and cryptographic data provenance.",
        body=body,
        key_numbers=key_numbers,
        criterion="All required packages present, RAM > 4 GB, and disk > 5 GB",
        status="INFO",
    )


if __name__ == "__main__":
    run_t00()

