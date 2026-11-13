"""The public extraction boundary must reject corruption and escaping paths."""
import base64
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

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
