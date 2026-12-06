"""Digest the Python source tree for experiment provenance."""

import hashlib
from pathlib import Path


SOURCE_ROOT = Path('.').resolve()


def sha256_src_tree() -> str:
    """Computes deterministic composite SHA-256 digest across all .py files in src/."""
    src_dir = SOURCE_ROOT / "src"
    if not src_dir.exists():
        return "none"
    hasher = hashlib.sha256()
    for py_file in sorted(src_dir.rglob("*.py")):
        rel = py_file.relative_to(SOURCE_ROOT).as_posix()
        hasher.update(rel.encode("utf-8"))
        try:
            hasher.update(py_file.read_bytes())
        except Exception:
            pass
    return hasher.hexdigest()
