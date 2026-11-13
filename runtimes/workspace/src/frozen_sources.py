"""Verify historical source bytes without importing historical implementations."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ARCHIVE = ROOT / "archive/judge_protocols_20260916/sources"


def verify_source_hashes(expected, *, root=ROOT, archive=SOURCE_ARCHIVE, allow_archive=True):
    """Audit may use sealed originals; executing new calls requires current bytes."""
    locations = {}
    for name, digest in expected.items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid source digest: " + name)
        current = root / name
        if current.is_file() and hashlib.sha256(current.read_bytes()).hexdigest() == digest:
            locations[name] = "working_tree"
            continue
        frozen = archive / digest
        if allow_archive and frozen.is_file() and hashlib.sha256(frozen.read_bytes()).hexdigest() == digest:
            locations[name] = "frozen_archive"
            continue
        raise ValueError("Frozen source changed or unavailable: " + name)
    return locations
