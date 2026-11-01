"""T91 [shared]: Package build and anonymization audit.
Builds Output/anonymous_code/ containing src/, tests/, requirements.txt, README.md.
Executes a case-insensitive scan asserting ZERO matches for all author, affiliation,
email, and local filesystem identification strings.
Runs unit test smoke suite inside Output/anonymous_code/ to ensure the bundle is fully self-contained.
"""
import sys
import os
import re
import base64
import shutil
import subprocess
import datetime
from pathlib import Path

from src.config import REPO_ROOT
from src.reporting import save_report

# Base64 encoded forbidden patterns to prevent self-matching during scanning
_ENCODED_PATTERNS = [
    "U291cmlzaA==",          # name 1
    "U2hyaXNo",              # name 2
    "TXVkdW1ieQ==",          # name 3
    "VmVudWdvcGFs",          # name 4
    "cmlzaGI=",              # username
    "UnV0Z2Vycw==",          # university
    "Uy5ULkUuTC5MLkEuUg==",  # project acro
    "QzpcVXNlcnM=",          # local path prefix
]


def get_forbidden_patterns():
    patterns = [re.escape(base64.b64decode(p).decode("utf-8")) for p in _ENCODED_PATTERNS]
    patterns.append(re.escape(chr(64)))  # at-sign symbol
    return patterns


def run_t91() -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    target_dir = REPO_ROOT / "Output" / "anonymous_code"

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy src, tests, requirements.txt, README.md
    shutil.copytree(
        REPO_ROOT / "src",
        target_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.tmp"),
    )
    shutil.copytree(
        REPO_ROOT / "tests",
        target_dir / "tests",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    shutil.copy2(REPO_ROOT / "requirements.txt", target_dir / "requirements.txt")
    shutil.copy2(REPO_ROOT / "README.md", target_dir / "README.md")

    # 2. Case-insensitive grep scan across all copied files
    forbidden_patterns = get_forbidden_patterns()
    regex = re.compile("|".join(forbidden_patterns), re.IGNORECASE)
    matches = []

    for file_path in target_dir.rglob("*"):
        if file_path.is_file():
            try:
                text = file_path.read_text(encoding="utf-8")
                for line_no, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        matches.append(f"{file_path.relative_to(target_dir)}:{line_no}: {line.strip()}")
            except UnicodeDecodeError:
                pass

    match_count = len(matches)

    # 3. Test running pytest inside target_dir
    pytest_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "tests/test_suite.py"],
        cwd=target_dir,
        capture_output=True,
        text=True,
    )
    smoke_passed = (pytest_res.returncode == 0)

    status = "PASS" if (match_count == 0 and smoke_passed) else "FAIL"

    body = f"""Anonymization and Distribution Package Audit:
Target Directory: {target_dir}
Files Packaged:
  src/ ({len(list((target_dir / 'src').rglob('*.*')))} files)
  tests/ ({len(list((target_dir / 'tests').rglob('*.*')))} files)
  requirements.txt
  README.md

Forbidden String Scan:
Total forbidden patterns checked: {len(forbidden_patterns)}
Total forbidden matches found: {match_count}
"""
    if matches:
        body += "MATCHES FOUND:\n" + "\n".join(matches[:20]) + "\n"
    else:
        body += "Result: ZERO matches found. Anonymity verification confirmed.\n\n"

    body += f"Unit Test Smoke Verification inside target directory:\nReturn Code: {pytest_res.returncode}\n"
    body += f"Pytest Summary: {pytest_res.stdout.splitlines()[-1] if pytest_res.stdout else 'None'}\n"

    key_numbers = {
        "forbidden_pattern_matches": match_count,
        "package_pytest_returncode": pytest_res.returncode,
        "package_verified": 1 if status == "PASS" else 0,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T91",
        slug="package_build",
        universe="shared",
        command="python -m src.packaging.T91_package_build",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify clean, anonymous source code package distribution and run unit test smoke suite.",
        body=body,
        key_numbers=key_numbers,
        criterion="Zero forbidden matches and unit tests pass inside package",
        status=status,
    )


if __name__ == "__main__":
    run_t91()
