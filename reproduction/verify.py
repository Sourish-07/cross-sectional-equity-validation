"""Verify the tracked paper evidence and rebuild its reported numbers and plots."""

import argparse
import hashlib
import json
from pathlib import Path

from src.multitrial.build_submission_evidence import build


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION = ROOT / "reproduction"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Output" / "reproduced-submission-3")
    parser.add_argument("--assets", type=Path, help="Also verify the release ZIPs in this directory")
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

    build(evidence, args.output)
    generated = json.loads((args.output / "evidence_manifest.json").read_bytes())
    if generated != manifest:
        raise ValueError("Rebuilt evidence differs from the manuscript manifest")
    expected = json.loads((REPRODUCTION / "expected_outputs.json").read_bytes())
    content = (args.output / "evidence_values.tex").read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != expected["evidence_values_tex_sha256_lf"]:
        raise ValueError("Rebuilt LaTeX values differ from the manuscript")
    print("Evidence and rebuilt manuscript values verified.")


if __name__ == "__main__":
    main()
