"""Conservative candidate-file checks. Prints rule names, never secret values."""
from pathlib import Path
import argparse
import gzip
import re
import json
import hashlib
import io
from functools import lru_cache
from evidence import iter_payloads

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
# Match identity/revision fingerprints without publishing the identifiers
# that the anonymous snapshot is intended to withhold.
IDENTITY_HASHES = {
    "ceb1ee1a558d4e5df8619af8d42807e973545c7ee990522b1474f8590facfcba",
    "47019326f31d33c2d0543a6db98d078086e3a77326bc7fb6b700be6ea4f02682",
    "5e42e5c6483833eb0a4fb292c5e5aecfb53563724a5ea4145b6bbe5bb132c25b",
    "375ec19d49a662ba8dd1200475b24a541da11d78ea17d31260d1f4fde0021e2a",
    "76b253ea0ab06b237651434d7c5cc18340f4955aaf0947f4af10e3802c2a9bbe",
}
REVISION_HASHES = {
    "99b1f4ba1b06a7f217387cdb91dc34079b544c3e67eb9b04bbd4774d1e0ab018",
    "3dc4037e4a3155940c6556be5dea58d073e76a4cdc866f54365b5ce76899639c",
}
# Short candidate prefixes cover the checked fingerprints without hashing
# every word in gigabytes of transcripts. Full identifiers remain withheld.
IDENTITY_TOKENS = re.compile(r"(?i)\b(?:jy|sc|li|se)[a-z0-9_-]{4,10}\b")
REVISION_TOKENS = re.compile(r"\b0[0-9a-fA-F]{39}\b")


@lru_cache(maxsize=65536)
def is_identity(word):
    return hashlib.sha256(word.encode()).hexdigest() in IDENTITY_HASHES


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
    }
    for name, pattern in rules.items():
        if any(trigger in text for trigger in triggers[name]) and pattern.search(text):
            yield name
    for match in IDENTITY_TOKENS.finditer(text):
        word = match.group()
        if len(word) not in (6, 8, 9, 12):
            continue
        if is_identity(word.lower()):
            if hashlib.sha256(word.encode()).hexdigest() not in permitted_author_hashes:
                yield "author identifier"
                break
    for match in REVISION_TOKENS.finditer(text):
        if hashlib.sha256(match.group().lower().encode()).hexdigest() in REVISION_HASHES:
            yield "identifying source revision"
            break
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
    if path.suffix == ".gz" and "evidence" in relative.parts and path.name.startswith("part-"):
        for record, raw in iter_payloads(path.read_bytes()):
            key = (record["path"], record["sha256"])
            if key != previous:
                tail = ""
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
    if path.name == "manifest.json" and '"prism-slot-probe-pretrained"' in text:
        # Compressed NPZ metadata can contain author/machine details even when
        # the numeric arrays and on-disk fragment names are clean.
        import numpy as np
        manifest = json.loads(text)
        for model, record in manifest["models"].items():
            chunks = []
            for i, part in enumerate(record["parts"]):
                expected = f"{model}.npz.part-{i:03d}.bin"
                if part["file"] != expected:
                    raise ValueError("Invalid model fragment path/order")
                chunks.append((path.parent / expected).read_bytes())
            with np.load(io.BytesIO(b"".join(chunks)), allow_pickle=False) as saved:
                for key in saved.files:
                    if saved[key].dtype.kind in "US":
                        for name in findings(str(saved[key].tolist())):
                            failures.append((str(relative) + " -> " + model + "/" + key, name))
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
