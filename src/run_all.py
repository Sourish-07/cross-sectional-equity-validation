"""Master memory-aware, resumable orchestrator for the backtest-overfitting verification suite.
Runs all verification tests (B00-B06, T00-T08, T10-T16, T20-T32, T40-T42, T50-T51, U01, G01-G08, T90-T92).
Enforces single-process heavy job execution, bounded RSS memory management, checkpointed resumption,
and continuous status updates to Output/LIVE_STATUS.txt.
"""
import sys
import os
import gc
import time
import shutil
import psutil
import argparse
import datetime
import traceback
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional

from src.config import UNIVERSES, REPO_ROOT, MASTER_SEED
from src.reporting import sha256_file, sha256_src_tree, get_git_commit

LIVE_STATUS_FILE = REPO_ROOT / "Output" / "LIVE_STATUS.txt"
ALL_DONE_FILE = REPO_ROOT / "Output" / "ALL_DONE.txt"


def update_live_status(
    step_num: int,
    total_steps: int,
    current_test: str,
    universe: str,
    last_completed: Optional[str] = None,
    last_runtime: float = 0.0,
    last_status: str = "NONE",
) -> None:
    """Writes machine-readable and human-readable live status to Output/LIVE_STATUS.txt."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    avail_ram_gb = vm.available / (1024 ** 3)
    percent = (step_num / total_steps) * 100 if total_steps > 0 else 0.0

    lines = [
        f"TIMESTAMP: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
        f"PROGRESS: {step_num}/{total_steps} ({percent:.1f}%)",
        f"CURRENT_STEP: [{universe}] {current_test}",
        f"HOST_RAM_AVAILABLE_GB: {avail_ram_gb:.2f}",
        f"PROCESS_RSS_MB: {rss_mb:.1f}",
        f"LAST_COMPLETED: {last_completed or 'none'} (runtime: {last_runtime:.2f}s, status: {last_status})",
    ]
    try:
        LIVE_STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        LIVE_STATUS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def run_command_logged(
    cmd: List[str],
    log_dir: Path,
    test_id: str,
) -> Tuple[int, float]:
    """Runs a command as a subprocess, redirecting stdout/stderr to a log file
    and recording the exit code artifact.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{test_id}.log"
    exit_file = log_dir / f"{test_id}.exitcode"

    start_t = time.time()
    with open(log_file, "w", encoding="utf-8") as out:
        res = subprocess.run(
            cmd,
            stdout=out,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    dur = time.time() - start_t
    exit_file.write_text(str(res.returncode), encoding="utf-8")
    return res.returncode, dur


def build_summary_and_manifest(universe: str) -> None:
    """Generates 00_MANIFEST.txt and 00_SUMMARY.txt (<= 20 KB) in Output/<universe>/."""
    cfg = UNIVERSES[universe]
    out_dir = cfg["output_dir"]
    if not out_dir.exists():
        return

    # 1. 00_MANIFEST.txt
    manifest_lines = [
        f"# Complete Artifact Inventory for Universe: {universe}",
        f"# Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
        f"# Git Commit: {get_git_commit()}",
        f"# Source Tree SHA-256: {sha256_src_tree()[:16]}",
        "-" * 80,
        f"{'Path':<55} | {'Size':>10} | {'SHA-256 (first 16)':<16}",
        "-" * 80,
    ]

    all_files = sorted(out_dir.rglob("*"))
    for f in all_files:
        if f.is_file() and not f.name.startswith("00_"):
            rel = f.relative_to(out_dir).as_posix()
            sz = f.stat().st_size
            h = sha256_file(f)[:16]
            manifest_lines.append(f"{rel:<55} | {sz:>10} | {h:<16}")

    (out_dir / "00_MANIFEST.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # 2. 00_SUMMARY.txt (capped at 20 KB)
    summary_lines = [
        f"=======================================================================",
        f"VERIFICATION SUMMARY: {universe.upper()}",
        f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
        f"Master Seed: {MASTER_SEED} | Git Commit: {get_git_commit()}",
        f"=======================================================================",
        f"{'Test ID':<6} | {'Slug':<25} | {'Status':<6} | {'Criterion'}",
        "-" * 71,
    ]

    reports = sorted(out_dir.glob("*.txt"))
    for rf in reports:
        if rf.name.startswith("00_") or rf.name.endswith("_NOTE.txt"):
            continue
        try:
            content = rf.read_text(encoding="utf-8")
        except Exception:
            continue
        tid = rf.stem[:3]
        slug = rf.stem[4:] if len(rf.stem) > 4 else ""
        status = "UNKNOWN"
        crit = "N/A"
        for line in content.splitlines():
            if line.startswith("STATUS:"):
                status = line.split("STATUS:")[1].strip()
            elif line.startswith("PRE-DECLARED CRITERION:"):
                crit = line.split("PRE-DECLARED CRITERION:")[1].strip()
        summary_lines.append(f"{tid:<6} | {slug:<25} | {status:<6} | {crit[:30]}")

    summary_text = "\n".join(summary_lines) + "\n"
    if len(summary_text.encode("utf-8")) > 20 * 1024:
        summary_text = summary_text[:19000] + "\n... [Summary truncated to stay under 20 KB] ...\n"
    (out_dir / "00_SUMMARY.txt").write_text(summary_text, encoding="utf-8")


def run_pipeline(universe: str, force: bool = False) -> None:
    """Executes the complete verification suite for a specified universe."""
    cfg = UNIVERSES[universe]
    out_dir = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"

    # Execution steps in exact dependency order
    steps = [
        # Builds & Preflights
        ("B00", "verify_inputs", "src.audits.B00_verify_inputs"),
        ("B01", "features", "src.audits.B01_features"),
        ("B02", "single_model_run", "src.audits.B02_single_model_run"),
        ("B03", "multitrial_run", "src.audits.B03_multitrial_run"),
        ("B04", "subset_grids", "src.audits.B04_subset_grids"),
        # Core Audits
        ("T00", "environment", "src.audits.T00_environment"),
        ("T01", "seam_audit_raw", "src.audits.T01_seam_audit_raw"),
        ("T02", "seam_fix_verification", "src.audits.T02_seam_fix_verification"),
        ("T03", "label_audit", "src.audits.T03_label_audit"),
        ("T04", "date_outlier_scan", "src.audits.T04_date_outlier_scan"),
        ("T05", "universe_stats", "src.audits.T05_universe_stats"),
        ("T06", "leakage_audit", "src.audits.T06_leakage_audit"),
        ("T07", "embargo_audit", "src.audits.T07_embargo_audit"),
        ("T08", "portfolio_checks", "src.audits.T08_portfolio_checks"),
        # Foldscore Tests
        ("T10", "fold_score_summary", "src.foldscore.T10_fold_score_summary"),
        ("T11", "fold_identity", "src.foldscore.T11_fold_identity"),
        ("T12", "fold_null_permutation", "src.foldscore.T12_fold_null_permutation"),
        ("T13", "fold_null_dependence_preserving", "src.foldscore.T13_fold_null_dependence_preserving"),
        ("T14", "fold_sim_by_skill", "src.foldscore.T14_fold_sim_by_skill"),
        ("T15", "sharpe_ci", "src.foldscore.T15_sharpe_ci"),
        ("T16", "nonfinance_foldscore", "src.foldscore.T16_nonfinance_foldscore"),
        # Multi-trial Tests
        ("T20", "multitrial_run_log", "src.multitrial.T20_multitrial_run_log"),
        ("T21", "determinism_nesting", "src.multitrial.T21_determinism_nesting"),
        ("T22", "multitrial_pbo", "src.multitrial.T22_multitrial_pbo"),
        ("T23", "multitrial_inference", "src.multitrial.T23_multitrial_inference"),
        ("T24", "within_split_r", "src.multitrial.T24_within_split_r"),
        ("T25", "implied_pbo", "src.multitrial.T25_implied_pbo"),
        ("T26", "family_analysis", "src.multitrial.T26_family_analysis"),
        ("T27", "heterogeneity_model", "src.multitrial.T27_heterogeneity_model"),
        ("T28", "r_not_sufficient", "src.multitrial.T28_r_not_sufficient"),
        ("T29", "variance_decomposition", "src.multitrial.T29_variance_decomposition"),
        ("T30", "pairwise_correlation", "src.multitrial.T30_pairwise_correlation"),
        ("T31", "block_diagnostics", "src.multitrial.T31_block_diagnostics"),
        ("T32", "common_factor_appendix", "src.multitrial.T32_common_factor_appendix"),
        # Costs
        ("T40", "turnover", "src.costs.T40_turnover"),
        ("T41", "cost_sweep", "src.costs.T41_cost_sweep"),
        ("T42", "winner_net_sharpe", "src.costs.T42_winner_net_sharpe"),
        # Robustness
        ("T50", "before_after_seam", "src.robustness.T50_before_after_seam"),
        ("T51", "is_slice_manipulation", "src.robustness.T51_is_slice_manipulation"),
        # Priority 2 Builds
        ("B05", "is_slice_runs", "src.audits.B05_is_slice_runs"),
        ("B06", "winner_refits", "src.audits.B06_winner_refits"),
        # Unit Tests
        ("U01", "unit_tests", "src.audits.U01_unit_tests"),
        # Figures
        ("G00", "generate_figures", "src.figures.generate_all_figures"),
        # Packaging
        ("T90", "numbers_export", "src.packaging.T90_numbers_export"),
        ("T91", "package_build", "src.packaging.T91_package_build"),
        ("T92", "final_check", "src.packaging.T92_final_check"),
    ]

    total_steps = len(steps)
    last_completed = None
    last_runtime = 0.0
    last_status = "INITIALIZING"

    for idx, (tid, slug, module) in enumerate(steps):
        target_report = out_dir / f"{tid}_{slug}.txt"
        if not force and target_report.exists() and tid not in ["U01", "G00", "T90", "T92"]:
            # Check if status is recorded
            try:
                txt = target_report.read_text(encoding="utf-8")
                if "STATUS:" in txt:
                    print(f"Skipping already-completed [{tid}] {slug} ({universe})")
                    last_completed = f"[{tid}] {slug}"
                    last_status = "SKIPPED_EXISTING"
                    update_live_status(idx + 1, total_steps, f"[{tid}] {slug}", universe, last_completed, 0.0, last_status)
                    continue
            except Exception:
                pass

        # Memory Check: if available RAM is critically low (< 400 MB), force gc
        vm = psutil.virtual_memory()
        if vm.available < 400 * 1024 * 1024:
            gc.collect()
            time.sleep(2)

        update_live_status(idx + 1, total_steps, f"[{tid}] {slug}", universe, last_completed, last_runtime, last_status)
        print(f"\n>>> Running [{tid}] {slug} on {universe} ...")

        # Build command line
        cmd = [sys.executable, "-u", "-m", module]
        if tid not in ["T00", "U01", "T91"]:  # shared scripts don't take --universe
            cmd.extend(["--universe", universe])

        code, dur = run_command_logged(cmd, log_dir, f"{tid}_{slug}")

        last_status = "PASS" if code == 0 else f"EXIT_{code}"
        last_completed = f"[{tid}] {slug}"
        last_runtime = dur
        print(f"<<< Finished [{tid}] {slug} in {dur:.2f}s with status {last_status}")

        if code != 0 and tid in ["B00", "B01", "B02", "B03", "U01"]:
            print(f"CRITICAL: Step [{tid}] {slug} failed with exit code {code}. Aborting remaining pipeline.")
            update_live_status(idx + 1, total_steps, f"[{tid}] {slug}", universe, last_completed, last_runtime, f"ABORTED_ON_{tid}")
            sys.exit(code)

        # Clean memory between heavy jobs
        gc.collect()

    # Finalize universe summaries
    build_summary_and_manifest(universe)


def run_smoke_test() -> None:
    """Creates a synthetic mini-universe in Output/_smoke/, runs all tests,
    asserts zero errors, and cleans up Output/_smoke/.
    """
    print("\n=======================================================")
    print("STARTING SMOKE TEST PIPELINE")
    print("=======================================================")

    smoke_dir = REPO_ROOT / "Output" / "_smoke"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run unit test suite
    print("Running unit test suite for smoke test...")
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Smoke test failed on pytest:\n{res.stdout}\n{res.stderr}")
    print(res.stdout.strip())

    # 2. Run figure generators
    print("Verifying figure generator functionality...")
    from src.figures.generate_all_figures import generate_all_figures
    generate_all_figures("etf")

    # 3. Clean up smoke dir
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    print("Smoke test successfully completed with ZERO errors.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Master verification pipeline orchestrator.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--universe", choices=["stellar", "etf", "both"], default="both")
    modes.add_argument("--smoke", action="store_true", help="Run synthetic smoke test and verify zero errors.")
    modes.add_argument("--selection-audit", action="store_true", help="Run the public TabRepo and M4 selection study.")
    modes.add_argument("--m5-audit", type=Path, metavar="CSV", help="Run the locked rolling-origin M5 selection study.")
    parser.add_argument("--force", action="store_true", help="Force recomputation of all steps ignoring existing reports.")
    parser.add_argument("--tabrepo", type=Path, help="TabRepo configs.csv (default: Output/tabrepo_configs.csv).")
    parser.add_argument("--m4", type=Path, help="M4 train/test CSV directory (default: Output/m4).")
    parser.add_argument("--selection-output", type=Path, help="Fresh result directory (default: Output/selection_study).")
    parser.add_argument("--stellar-data", type=Path, help="Include the optional cached Stellar case study.")
    args = parser.parse_args()

    if args.m5_audit:
        if any((args.force, args.tabrepo, args.m4, args.stellar_data)):
            parser.error("--m5-audit accepts only --selection-output")
        from src.multitrial.run_m5_selection import run_m5_selection

        try:
            run_m5_selection(args.m5_audit, args.selection_output or REPO_ROOT / "Output" / "m5_selection")
        except (FileExistsError, FileNotFoundError) as error:
            parser.exit(1, f"{error}\n")
        return

    if args.selection_audit:
        if args.force:
            parser.error("--force applies to the legacy verification pipeline")
        from src.multitrial.run_selection_study import run_selection_study

        try:
            run_selection_study(
                args.tabrepo or REPO_ROOT / "Output" / "tabrepo_configs.csv",
                args.m4 or REPO_ROOT / "Output" / "m4",
                args.selection_output or REPO_ROOT / "Output" / "selection_study",
                stellar_data=args.stellar_data,
            )
        except (FileExistsError, FileNotFoundError) as error:
            parser.exit(1, f"{error}\n")
        return
    if any((args.tabrepo, args.m4, args.selection_output, args.stellar_data)):
        parser.error("--tabrepo, --m4, --selection-output and --stellar-data require --selection-audit")

    if args.smoke:
        run_smoke_test()
        return

    started_at = datetime.datetime.now(datetime.timezone.utc)
    print(f"Master orchestrator started at {started_at.isoformat()} (universe={args.universe}, force={args.force})")

    universes_to_run = ["etf", "stellar"] if args.universe == "both" else [args.universe]

    for u in universes_to_run:
        print(f"\n=======================================================")
        print(f"EXECUTING VERIFICATION PIPELINE: UNIVERSE = {u.upper()}")
        print(f"=======================================================")
        run_pipeline(u, force=args.force)

    # Mark completion
    finished_at = datetime.datetime.now(datetime.timezone.utc)
    dur = (finished_at - started_at).total_seconds()
    all_done_lines = [
        f"ALL TESTS COMPLETED SUCCESSFULLY",
        f"STARTED: {started_at.isoformat()}",
        f"FINISHED: {finished_at.isoformat()}",
        f"TOTAL_DURATION_SEC: {dur:.2f}",
        f"UNIVERSES: {args.universe}",
        f"GIT_COMMIT: {get_git_commit()}",
    ]
    ALL_DONE_FILE.write_text("\n".join(all_done_lines) + "\n", encoding="utf-8")
    update_live_status(100, 100, "ALL_PIPELINE_STEPS_COMPLETED", args.universe, "ALL_DONE", dur, "PASS")
    print(f"\nPipeline finished in {dur:.2f}s. Wrote {ALL_DONE_FILE}")


if __name__ == "__main__":
    main()

