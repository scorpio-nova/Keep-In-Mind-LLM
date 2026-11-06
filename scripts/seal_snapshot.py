"""Explicitly refresh candidate hashes after reviewing deliberate edits."""
from pathlib import Path
import argparse
import hashlib
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path.cwd())
args = parser.parse_args()
root = args.root.resolve()
skip = {".git", ".pytest_cache", "__pycache__", "build", "dist", "artifacts"}
files = {}
for path in sorted(root.rglob("*")):
    relative = path.relative_to(root)
    if any(p in skip or p.startswith(".venv") or p.endswith(".egg-info") for p in relative.parts):
        continue
    if relative.as_posix() == "release-manifest.json":
        continue
    if path.is_symlink():
        raise ValueError("Refusing to seal a symlink: " + str(relative))
    if path.is_file():
        files[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
(root / "release-manifest.json").write_text(json.dumps({
    "schema_version": 1, "release_id": "paper-final-v37", "files": files,
}, indent=2) + "\n")
print(f"Sealed {len(files)} reviewed candidate files")
