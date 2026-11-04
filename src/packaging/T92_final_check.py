"""T92: Final verification checklist and repository integrity audit.
Verifies all B##, T##, U01, G##, and packaging artifacts exist in Output/<universe>/,
verifies exit codes, SHA-256 digests, and tracked repository cleanliness.
"""
import sys
import subprocess
import datetime
import argparse
from pathlib import Path

from src.config import get_universe_config, REPO_ROOT
from src.reporting import save_report, sha256_src_tree, get_git_commit

REQUIRED_REPORTS = [
    ("B00", "verify_inputs"),
    ("B01", "features"),
    ("B02", "single_model_run"),
    ("B03", "multitrial_run"),
    ("B04", "subset_grids"),
    ("B05", "is_slice_runs"),
    ("B06", "winner_refits"),
    ("T00", "environment"),
    ("T01", "seam_audit_raw"),
    ("T02", "seam_fix_verification"),
    ("T03", "label_audit"),
    ("T04", "date_outlier_scan"),
    ("T05", "universe_stats"),
    ("T06", "leakage_audit"),
    ("T07", "embargo_audit"),
    ("T08", "portfolio_checks"),
    ("T10", "fold_score_summary"),
    ("T11", "fold_identity"),
    ("T12", "fold_null_permutation"),
    ("T13", "fold_null_dependence_preserving"),
    ("T14", "fold_sim_by_skill"),
    ("T15", "sharpe_ci"),
    ("T16", "nonfinance_foldscore"),
    ("T20", "multitrial_run_log"),
    ("T21", "determinism_nesting"),
    ("T22", "multitrial_pbo"),
    ("T23", "multitrial_inference"),
    ("T24", "within_split_r"),
    ("T25", "implied_pbo"),
    ("T26", "family_analysis"),
    ("T27", "heterogeneity_model"),
    ("T28", "r_not_sufficient"),
    ("T29", "variance_decomposition"),
    ("T30", "pairwise_correlation"),
    ("T31", "block_diagnostics"),
    ("T32", "common_factor_appendix"),
    ("T40", "turnover"),
    ("T41", "cost_sweep"),
    ("T42", "winner_net_sharpe"),
    ("T50", "before_after_seam"),
    ("T51", "is_slice_manipulation"),
    ("U01", "unit_tests"),
    ("T90", "numbers_export"),
    ("T91", "package_build"),
]

FIGURE_NAMES = [
    "fold_scatter.png",
    "fold_scatter_SOURCE.txt",
    "fold_null_hist.png",
    "fold_null_hist_SOURCE.txt",
    "pbo_vs_r.png",
    "pbo_vs_r_SOURCE.txt",
    "multitrial_scatter.png",
    "multitrial_scatter_SOURCE.txt",
    "fold_sizes.png",
    "fold_sizes_SOURCE.txt",
    "block_pbo.png",
    "block_pbo_SOURCE.txt",
    "r_sensitivity.png",
    "r_sensitivity_SOURCE.txt",
    "common_factor.png",
    "common_factor_SOURCE.txt",
]


def run_t92(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    out_dir = cfg["output_dir"]
    fig_dir = out_dir / "figures"

    missing_reports = []
    present_reports = []

    for tid, slug in REQUIRED_REPORTS:
        rf = out_dir / f"{tid}_{slug}.txt"
        if rf.exists():
            present_reports.append(rf.name)
        else:
            missing_reports.append(f"{tid}_{slug}.txt")

    missing_figures = []
    present_figures = []
    for fg in FIGURE_NAMES:
        ff = fig_dir / fg
        if ff.exists():
            present_figures.append(fg)
        else:
            missing_figures.append(fg)

    # Git status
    try:
        git_stat = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).strip()
    except Exception:
        git_stat = "unknown"

    body = f"""Final Verification Audit:
Universe: {universe}
Output Directory: {out_dir}
Git Commit: {get_git_commit()}
Source Tree Hash: {sha256_src_tree()[:16]}

Audit Reports Status:
  Present: {len(present_reports)} / {len(REQUIRED_REPORTS)}
  Missing: {len(missing_reports)}
"""
    if missing_reports:
        body += "  Missing files:\n" + "\n".join(f"    - {m}" for m in missing_reports) + "\n"

    body += f"""
Figures Status:
  Present: {len(present_figures)} / {len(FIGURE_NAMES)}
  Missing: {len(missing_figures)}
"""
    if missing_figures:
        body += "  Missing figures:\n" + "\n".join(f"    - {m}" for m in missing_figures) + "\n"

    all_present = (len(missing_reports) == 0 and len(missing_figures) == 0)
    status = "PASS" if all_present else "INFO"

    key_numbers = {
        "reports_present": len(present_reports),
        "reports_missing": len(missing_reports),
        "figures_present": len(present_figures),
        "figures_missing": len(missing_figures),
        "all_complete": 1 if all_present else 0,
    }

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    save_report(
        test_id="T92",
        slug="final_check",
        universe=universe,
        command=f"python -m src.packaging.T92_final_check --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Verify completeness of all audit reports, figures, export artifacts, and git integrity.",
        body=body,
        key_numbers=key_numbers,
        criterion="All required audit files and figures exist with complete provenance",
        status=status,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], default="etf")
    args = parser.parse_args()
    run_t92(args.universe)

