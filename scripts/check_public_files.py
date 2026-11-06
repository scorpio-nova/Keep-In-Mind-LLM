"""Conservative candidate-file checks. Prints rule names, never secret values."""
from pathlib import Path
import argparse
import gzip
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path.cwd())
args = parser.parse_args()
root = args.root.resolve()
skip = {".git", ".pytest_cache", "__pycache__", "build", "dist", "artifacts"}
rules = {
    "personal filesystem path": re.compile(r"/(?:Users|home|cephfs|root)/[A-Za-z0-9]"),
    "private network address": re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"),
    "credential-like token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{24,})\b"),
    "private key material": re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
}
failures = []
count = 0
for path in sorted(root.rglob("*")):
    relative = path.relative_to(root)
    if any(p in skip or p.startswith(".venv") or p.endswith(".egg-info") for p in relative.parts):
        continue
    if path.is_symlink():
        failures.append((str(relative), "symlink"))
        continue
    if not path.is_file():
        continue
    count += 1
    if path.name == ".env" or path.name.startswith(".env.") or path.name in {".deepseek_key", "id_rsa", "id_ed25519"}:
        failures.append((str(relative), "private file name"))
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    # This scanner's own key-material regex is an example, not a credential.
    for name, pattern in rules.items():
        if pattern.search(text):
            failures.append((str(relative), name))
    if path.suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            continue
        reader = PdfReader(path)
        texts = [str(dict(reader.metadata or {}))] + [page.extract_text() or "" for page in reader.pages]
        for name, pattern in rules.items():
            if any(pattern.search(t) for t in texts):
                failures.append((str(relative), "PDF " + name))
if failures:
    for path, rule in failures:
        print(path + ": " + rule)
    raise SystemExit(1)
print(f"Checked {count} candidate files; no configured private-path/token findings")
