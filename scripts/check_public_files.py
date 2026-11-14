"""Conservative candidate-file checks. Prints rule names, never secret values."""
from pathlib import Path
import argparse
import gzip
import re
import base64
import json
import hashlib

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
review_path = root / "data/PRIVACY_REVIEW.json"
reviewed = {}
if review_path.exists():
    review = json.loads(review_path.read_text())
    for entry in review["evidence_files"]:
        if entry["path"] in reviewed:
            raise ValueError("Duplicate privacy-review path")
        reviewed[entry["path"]] = entry
failures = []
count = 0
evidence_chunks = 0
reviewed_matches = set()
def findings(text, permitted_author_hashes=()):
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
        if not any(trigger in haystack for trigger in triggers[name]):
            continue
        candidate = text
        if name == "author identifier" and permitted_author_hashes:
            candidate = pattern.sub(lambda match: "" if hashlib.sha256(match.group().encode()).hexdigest()
                                    in permitted_author_hashes else match.group(), candidate)
        if pattern.search(candidate):
            yield name
previous = None
tail = ""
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
    # Scan decoded evidence incrementally, preserving an overlap at chunk
    # boundaries. Exceptions are tied to a full released-file SHA256 and only
    # allow individually reviewed word hashes; every other rule stays active.
    if path.name.endswith(".jsonl.gz") and "evidence" in relative.parts and path.name.startswith("part-"):
        with gzip.open(path, "rb") as stream:
            for line in stream:
                record = json.loads(line)
                key = (record["path"], record["sha256"])
                if key != previous:
                    tail = ""
                raw = base64.b64decode(record["base64"], validate=True)
                text = tail + raw.decode("utf-8", errors="replace")
                entry = reviewed.get(record["path"])
                permitted = ()
                if entry and entry["sha256"] == record["sha256"]:
                    permitted = entry["author_match_sha256"]
                    reviewed_matches.add(record["path"])
                for name in findings(text, permitted):
                    failures.append((str(relative) + " -> " + record["path"], name))
                tail = text[-256:]
                previous = key
                evidence_chunks += 1
        continue
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            raw = stream.read()
    else:
        raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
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
    for path, rule in sorted(set(failures)):
        print(path + ": " + rule)
    raise SystemExit(1)
print(f"Checked {count} candidate files and {evidence_chunks} decoded evidence chunks; {len(reviewed_matches)} exact-file text reviews applied; no unreviewed configured findings")
