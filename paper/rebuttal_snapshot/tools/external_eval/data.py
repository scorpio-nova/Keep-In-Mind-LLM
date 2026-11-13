"""Load the self-contained, hash-checked formal figure snapshot."""
import gzip
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "figures/data/external_eval"


def load():
    path = OUT / "observations.json.gz"
    provenance = json.loads((OUT / "provenance.json").read_text())
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != provenance["snapshot_sha256"]:
        raise ValueError("Figure snapshot checksum does not match provenance.json")
    return json.loads(gzip.decompress(payload))


_snapshot = load()
MODELS = [tuple(m) for m in _snapshot["models"]]
NS = _snapshot["object_counts"]
GROUPS = _snapshot["groups"]
del _snapshot
