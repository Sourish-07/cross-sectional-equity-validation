"""U01 [shared]: Unit test suite verification report.
Runs pytest -v tests/test_suite.py via subprocess, parses 12 passing items,
and writes U01_unit_tests.txt to Output/stellar/ and Output/stellar_etf/.
"""
import sys
import subprocess
import datetime
from pathlib import Path

from src.reporting import save_report


def run_u01() -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cmd = [sys.executable, "-m", "pytest", "-v", "tests/test_suite.py"]

    result = subprocess.run(cmd, capture_output=True, text=True)
    finished_at = datetime.datetime.now(datetime.timezone.utc)

    output = result.stdout + "\n" + result.stderr
    passed_count = output.count(" PASSED")
    failed_count = output.count(" FAILED")
    error_count = output.count(" ERROR")

    status = "PASS" if (result.returncode == 0 and passed_count == 12 and failed_count == 0) else "FAIL"

    body = f"""Pytest Execution Output:
-----------------------------------------------------------------------
{output.strip()}
"""

    key_numbers = {
        "tests_passed": passed_count,
        "tests_failed": failed_count,
        "tests_error": error_count,
        "return_code": result.returncode,
    }

    save_report(
        test_id="U01",
        slug="unit_tests",
        universe="shared",
        command="python -m src.audits.U01_unit_tests",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify core mathematical correctness, boundary edge cases, and portfolio formulas across 12 unit tests.",
        body=body,
        key_numbers=key_numbers,
        criterion="12 of 12 unit tests pass",
        status=status,
    )


if __name__ == "__main__":
    run_u01()

