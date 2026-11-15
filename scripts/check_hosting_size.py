"""Check the current source tree against the free hosting allowance.

Counts source-file bytes, including this release's manifests, rather than Git
object history or extracted verification output. Uses the same exclusions as
the release sealer. Does not contact the hosting service or alter the repo.
"""
import argparse
import json
from pathlib import Path


def measure(root):
    skip = {".git", ".pytest_cache", "__pycache__", "build", "dist", "artifacts"}
    rows = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if any(x in skip or x.startswith(".venv") or x.endswith(".egg-info") for x in rel.parts):
            continue
        if p.is_symlink():
            raise ValueError("Unexpected symlink in hosting candidate")
        if p.is_file():
            rows.append((rel.as_posix(), p.stat().st_size))
    size = sum(n for _, n in rows)
    maximum = max((n for _, n in rows), default=0)
    limit = 2 * 1024 ** 3
    return dict(status="pass" if size < limit and maximum < 8_000_000 else "over_limit",
                # Keep display precision stable when this report is itself
                # included in the byte count. Exact bytes remain authoritative.
                source_files=len(rows), source_bytes=size, source_gib=round(size / 1024 ** 3, 6),
                free_limit_bytes=limit, remaining_bytes=limit - size, largest_file_bytes=maximum,
                scope="Current source tree; Git history and extracted build artifacts excluded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = measure(args.root.resolve())
    print(json.dumps(result, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)
