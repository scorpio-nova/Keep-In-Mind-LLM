"""The public extraction boundary must reject corruption and escaping paths."""
import base64
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

spec = importlib.util.spec_from_file_location("evidence", Path(__file__).resolve().parents[1] / "scripts/evidence.py")
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def fixture(root, name="results/sample.json", content=b'{"answer":"LEFT"}\n'):
    root.mkdir()
    digest = hashlib.sha256(content).hexdigest()
    record = dict(path=name, bytes=len(content), sha256=digest, part=0, base64=base64.b64encode(content).decode())
    shard = gzip.compress((json.dumps(record) + "\n").encode(), mtime=0)
    (root / "part.gz").write_bytes(shard)
    inventory = gzip.compress((json.dumps(dict(path=name, bytes=len(content), sha256=digest, group="test")) + "\n").encode(), mtime=0)
    (root / "files.gz").write_bytes(inventory)
    (root / "registry.json").write_text(json.dumps(dict(files=1,
        inventory=dict(path="files.gz", sha256=hashlib.sha256(inventory).hexdigest()),
        groups=[dict(id="test", files=1, shards=[dict(path="part.gz", bytes=len(shard), sha256=hashlib.sha256(shard).hexdigest())])])))


def test_verified_roundtrip_and_refuses_existing_output(tmp_path):
    root, out = tmp_path / "evidence", tmp_path / "out"
    fixture(root)
    assert evidence.restore(root, out)["files"] == 1
    assert (out / "results/sample.json").read_bytes() == b'{"answer":"LEFT"}\n'
    with pytest.raises(FileExistsError):
        evidence.restore(root, out)


@pytest.mark.parametrize("name", ["../escape.json", "/escape.json", "a/../../escape.json", "a\\escape.json"])
def test_rejects_unsafe_paths(tmp_path, name):
    root = tmp_path / "evidence"
    fixture(root, name=name)
    with pytest.raises(ValueError, match="Unsafe evidence path"):
        evidence.restore(root, tmp_path / "out")


def test_rejects_modified_shard(tmp_path):
    root = tmp_path / "evidence"
    fixture(root)
    with (root / "part.gz").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="Shard integrity"):
        evidence.restore(root)


def test_chunks_across_concatenated_gzip_members(tmp_path):
    root = tmp_path / "evidence"
    content = b'{"answer":"LEFT"}\n'
    fixture(root, content=content)
    records = []
    for part, chunk in enumerate([content[:7], content[7:]]):
        records.append(gzip.compress((json.dumps(dict(path="results/sample.json", bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(), part=part,
            base64=base64.b64encode(chunk).decode())) + "\n").encode(), mtime=0))
    raw = b"".join(records)
    (root / "part.gz").write_bytes(raw)
    p = root / "registry.json"
    registry = json.loads(p.read_text())
    registry["groups"][0]["shards"][0].update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    p.write_text(json.dumps(registry))
    out = tmp_path / "out"
    assert evidence.restore(root, out)["files"] == 1
    assert (out / "results/sample.json").read_bytes() == content


def binary_shard(root, payload, *, chunk_bytes=None, trailer=b"\n"):
    header = dict(path="results/sample.json", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                  part=0, chunk_bytes=len(payload) if chunk_bytes is None else chunk_bytes)
    raw = gzip.compress((json.dumps(header) + "\n").encode() + payload + trailer, mtime=0)
    (root / "part.gz").write_bytes(raw)
    p = root / "registry.json"
    registry = json.loads(p.read_text())
    registry["groups"][0]["shards"][0].update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    p.write_text(json.dumps(registry))


@pytest.mark.parametrize("payload", [b"", b'\x00\xff\n{\"fake\":1}\n\x80', "真实回答\nLEFT".encode()])
def test_binary_roundtrip_arbitrary_bytes(tmp_path, payload):
    root = tmp_path / "evidence"
    fixture(root, content=payload)
    binary_shard(root, payload)
    out = tmp_path / "out"
    assert evidence.restore(root, out)["files"] == 1
    assert (out / "results/sample.json").read_bytes() == payload


@pytest.mark.parametrize("length", [-1, 1024 * 1024 + 1, True, "1"])
def test_binary_rejects_invalid_lengths(tmp_path, length):
    root = tmp_path / "evidence"
    fixture(root)
    binary_shard(root, b"x", chunk_bytes=length)
    with pytest.raises(ValueError, match="chunk length"):
        evidence.restore(root)


def test_binary_rejects_missing_delimiter(tmp_path):
    root = tmp_path / "evidence"
    fixture(root)
    binary_shard(root, b"x", trailer=b"")
    with pytest.raises(ValueError, match="Truncated evidence chunk"):
        evidence.restore(root)


def test_repack_preserves_inventory_and_exact_released_bytes(tmp_path):
    source, packed = tmp_path / "legacy", tmp_path / "binary"
    payload = b'\x00\xff\n' + "真实 transcript 和 verdict".encode()
    fixture(source, content=payload)
    script = Path(__file__).resolve().parents[1] / "scripts/repack_evidence.py"
    subprocess.run([sys.executable, str(script), "--source", str(source), "--output", str(packed)], check=True)
    assert (packed / "files.gz").read_bytes() == (source / "files.gz").read_bytes()
    registry = json.loads((packed / "registry.json").read_text())
    assert registry["format"] == "gzip-binary-chunks-v2"
    assert evidence.restore(packed, tmp_path / "out")["bytes"] == len(payload)
    assert (tmp_path / "out/results/sample.json").read_bytes() == payload
