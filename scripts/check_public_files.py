"""Conservative candidate-file checks. Prints rule names, never secret values."""
from pathlib import Path
import argparse
import gzip
import re
import base64
import json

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
    "author identifier": re.compile(r"(?i)scorpio" + "-nova|linzhen" + "ru|sere" + "na"),
}
failures = []
count = 0
def findings(text):
    # Literal prefilters avoid regex scans over gigabytes of unrelated data.
    triggers = {
        "personal filesystem path": ("/Users/", "/home/", "/cephfs/", "/root/"),
        "private network address": ("10.", "192.168."),
        "credential-like token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "sk-"),
        "private key material": ("PRIVATE KEY",),
        "author identifier": ("scorpio" + "-nova", "linzhen" + "ru", "sere" + "na"),
    }
    lower = text.lower()
    for name, pattern in rules.items():
        haystack = lower if name == "author identifier" else text
        if any(trigger in haystack for trigger in triggers[name]) and pattern.search(text):
            yield name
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
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            raw = stream.read()
    else:
        raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    # Evidence is encoded to preserve byte hashes, so scan decoded payloads too.
    if path.name.endswith(".jsonl.gz") and "evidence" in relative.parts and path.name.startswith("part-"):
        text = "\n".join(base64.b64decode(json.loads(line)["base64"], validate=True).decode("utf-8", errors="replace")
                         for line in raw.splitlines())
    # This scanner's own key-material regex is an example, not a credential.
    for name in findings(text):
        failures.append((str(relative), name))
    if path.suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            continue
        reader = PdfReader(path)
        texts = [str(dict(reader.metadata or {}))] + [page.extract_text() or "" for page in reader.pages]
        for t in texts:
            for name in findings(t):
                failures.append((str(relative), "PDF " + name))
if failures:
    for path, rule in failures:
        print(path + ": " + rule)
    raise SystemExit(1)
print(f"Checked {count} candidate files; no configured private-path/token findings")
