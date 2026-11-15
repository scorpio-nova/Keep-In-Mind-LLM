"""A reviewed scientific word must not exempt changed files or other secrets."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pytest

SCANNER = Path(__file__).resolve().parents[1] / "scripts/check_public_files.py"


def scan(root, text, *, reviewed=True, matching_hash=True, binary=False):
    payload = text.encode()
    digest = hashlib.sha256(payload).hexdigest()
    group = root / "data/evidence/test"
    group.mkdir(parents=True)
    record = dict(path="raw/generation.json", bytes=len(payload), sha256=digest, part=0,
                  base64=base64.b64encode(payload).decode())
    if binary:
        record.pop("base64")
        record["chunk_bytes"] = len(payload)
        raw = (json.dumps(record) + "\n").encode() + payload + b"\n"
        name = "part-00000.chunks.gz"
    else:
        raw = (json.dumps(record) + "\n").encode()
        name = "part-00000.jsonl.gz"
    (group / name).write_bytes(gzip.compress(raw, mtime=0))
    if reviewed:
        word_hash = hashlib.sha256(("Sere" + "na").encode()).hexdigest()
        review = dict(evidence_files=[dict(path=record["path"], sha256=digest if matching_hash else "0" * 64,
                                         author_match_sha256=[word_hash])])
        (root / "data/PRIVACY_REVIEW.json").write_text(json.dumps(review))
    return subprocess.run([sys.executable, str(SCANNER), "--root", str(root)], capture_output=True, text=True)


def test_exact_review_keeps_generated_scientific_text(tmp_path):
    assert scan(tmp_path, "Sere" + "na").returncode == 0


def test_review_cannot_exempt_changed_content(tmp_path):
    result = scan(tmp_path, "Sere" + "na", matching_hash=False)
    assert result.returncode == 1
    assert "author identifier" in result.stdout


def test_review_cannot_exempt_private_paths(tmp_path):
    result = scan(tmp_path, "Sere" + "na " + "/Users/" + "test-person/cache")
    assert result.returncode == 1
    assert "personal filesystem path" in result.stdout


def test_review_cannot_exempt_credentials(tmp_path):
    result = scan(tmp_path, "Sere" + "na " + "gh" + "p_" + "a" * 30)
    assert result.returncode == 1
    assert "credential-like token" in result.stdout


@pytest.mark.parametrize("binary", [False, True])
def test_transport_cannot_hide_private_path(tmp_path, binary):
    result = scan(tmp_path, "/Users/" + "test-person/cache", reviewed=False, binary=binary)
    assert result.returncode == 1
    assert "personal filesystem path" in result.stdout


def test_binary_transport_supports_exact_scientific_review(tmp_path):
    assert scan(tmp_path, "Sere" + "na", binary=True).returncode == 0


def test_case_variant_requires_its_own_exact_review(tmp_path):
    assert scan(tmp_path, ("Sere" + "na").upper()).returncode == 1


@pytest.mark.parametrize("metadata", ["/home/" + "test-person/cache", "Sere" + "na"])
def test_npz_metadata_cannot_hide_inside_model_fragments(tmp_path, metadata):
    import io
    import numpy as np

    folder = tmp_path / "models"
    folder.mkdir()
    stream = io.BytesIO()
    np.savez_compressed(stream, basis=np.ones((2, 1)), metadata=np.asarray(metadata))
    (folder / "1d.npz.part-000.bin").write_bytes(stream.getvalue())
    manifest = dict(format="prism-slot-probe-pretrained",
                    models={"1d": dict(parts=[dict(file="1d.npz.part-000.bin")])})
    (folder / "manifest.json").write_text(json.dumps(manifest))
    assert scan(tmp_path, "ordinary evidence", reviewed=False).returncode == 1
