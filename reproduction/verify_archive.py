"""Verify the historical research archives against the checked-in inventory."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


INVENTORY = Path(__file__).with_name("stellar-tree-reconciliation.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory holding the downloaded ZIPs")
    args = parser.parse_args()
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))

    for name, expected in inventory["assets"].items():
        path = args.directory / name
        with path.open("rb") as stream:
            archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != expected["bytes"] or archive_hash != expected["sha256"]:
            raise ValueError(f"Archive differs from the published inventory: {name}")

        with zipfile.ZipFile(path) as archive:
            members = json.loads(archive.read("archive-member-checksums.json"))
            expected_names = set(members) | {"archive-member-checksums.json", "origin-map.csv"}
            found_names = archive.namelist()
            if len(found_names) != len(expected_names) or set(found_names) != expected_names:
                raise ValueError(f"Unexpected archive members: {name}")
            if len(members) != expected["payload_files"]:
                raise ValueError(f"Unexpected number of research files: {name}")
            for member, metadata in members.items():
                with archive.open(member) as stream:
                    member_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                if (
                    archive.getinfo(member).file_size != metadata["bytes"]
                    or member_hash != metadata["sha256"]
                ):
                    raise ValueError(f"Archive member differs from the manifest: {name}/{member}")
            print(f"Verified {name} and its {len(members)} research files.")


if __name__ == "__main__":
    main()
