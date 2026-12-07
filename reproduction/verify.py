"""Verify the tracked paper evidence and rebuild its reported numbers and plots."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from src.multitrial.build_submission_evidence import build


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION = ROOT / "reproduction"
MANUSCRIPT = ROOT / "paper" / "submission-3"
FIGURES = ("policy_disagreement.pdf", "ucr_policy_gains.pdf")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def without_pdf_creation_date(path: Path) -> bytes:
    return re.sub(rb"/CreationDate \(D:[^)]*\)", b"/CreationDate (normalized)", path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Output" / "reproduced-submission-3")
    parser.add_argument("--assets", type=Path, help="Also verify the release ZIPs in this directory")
    parser.add_argument("--historical-predictions", type=Path,
                        help="Also verify the historical prediction-columns ZIP")
    parser.add_argument("--check-figures", action="store_true",
                        help="Compare regenerated figure PDFs, ignoring creation timestamps")
    args = parser.parse_args()
    evidence = REPRODUCTION / "evidence"
    manifest = json.loads((REPRODUCTION / "evidence_manifest.json").read_bytes())
    for name, expected in manifest["input_sha256"].items():
        if digest(evidence / name) != expected:
            raise ValueError(f"Evidence checksum mismatch: {name}")
    if args.assets:
        assets = json.loads((REPRODUCTION / "release-assets.json").read_bytes())
        for name, item in assets.items():
            if digest(args.assets / name) != item["sha256"]:
                raise ValueError(f"Release checksum mismatch: {name}")
    if args.historical_predictions:
        release = json.loads((REPRODUCTION / "historical-predictions-release.json").read_bytes())
        if digest(args.historical_predictions) != release["sha256"]:
            raise ValueError("Historical prediction release checksum mismatch")
        print("Historical prediction archive verified.")

    build(evidence, args.output)
    generated = json.loads((args.output / "evidence_manifest.json").read_bytes())
    if generated != manifest:
        raise ValueError("Rebuilt evidence differs from the manuscript manifest")
    expected = json.loads((REPRODUCTION / "expected_outputs.json").read_bytes())
    for name, checksum in expected["submission_files_sha256"].items():
        if digest(MANUSCRIPT / name) != checksum:
            raise ValueError(f"Packaged manuscript file differs from the published version: {name}")
    content = (args.output / "evidence_values.tex").read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != expected["evidence_values_tex_sha256_lf"]:
        raise ValueError("Rebuilt LaTeX values differ from the manuscript")
    if content != (MANUSCRIPT / "evidence_values.tex").read_text(encoding="utf-8"):
        raise ValueError("The LaTeX values included in the shipped PDF sources are out of date")
    sources = "\n".join((MANUSCRIPT / name).read_text(encoding="utf-8")
                        for name in ("main.tex", "selection_revision_results.tex"))
    used_cells = set(re.findall(r"\\Evidence\{([^}]+)\}", sources))
    defined_cells = set(re.findall(r"\\csname evidence@([^\\]+)\\endcsname", content))
    if missing := used_cells - defined_cells:
        raise ValueError(f"Manuscript uses undefined evidence cells: {', '.join(sorted(missing))}")
    if args.check_figures:
        for name in FIGURES:
            if without_pdf_creation_date(args.output / name) != without_pdf_creation_date(MANUSCRIPT / name):
                raise ValueError(f"Rebuilt figure differs from the shipped figure: {name}")
        print("Both shipped figure PDFs match the regenerated files, ignoring creation timestamps.")
    print("Evidence and rebuilt manuscript values verified.")


if __name__ == "__main__":
    main()
