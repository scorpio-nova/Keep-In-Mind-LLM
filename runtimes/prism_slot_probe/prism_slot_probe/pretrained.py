"""Load the two bundled, frozen original PRISM probes using package paths."""
import hashlib
import io
import json
from pathlib import Path

from .probe import SlotProbe, _integer


_MODELS = Path(__file__).resolve().parent / "models"
DATASETS = ("original/1d", "original/2d", "positive_control/1d", "positive_control/2d")


def load_pretrained(dimension: int) -> SlotProbe:
    """Load original 1D/2D U and W; no repository, download, or fitting needed."""
    dimension = _integer(dimension, "dimension")
    if dimension not in (1, 2):
        raise ValueError("dimension must be 1 or 2")
    manifest = json.loads((_MODELS / "manifest.json").read_text(encoding="utf-8"))
    record = manifest["models"][f"{dimension}d"]
    path = _MODELS / f"{dimension}d.npz"
    if path.is_symlink():
        raise ValueError("Bundled model must not be a symlink")
    if path.exists():
        raw = path.read_bytes()
    else:
        parts = record.get("parts", [])
        if not parts:
            raise FileNotFoundError(f"Bundled model and fragments missing: {path.name}")
        chunks = []
        for i, part in enumerate(parts):
            expected = f"{dimension}d.npz.part-{i:03d}.bin"
            if part.get("file") != expected:
                raise ValueError("Invalid bundled model fragment order/path")
            fragment = _MODELS / expected
            if fragment.is_symlink():
                raise ValueError("Bundled model fragment must not be a symlink")
            chunk = fragment.read_bytes()
            if len(chunk) != part["bytes"] or hashlib.sha256(chunk).hexdigest() != part["sha256"]:
                raise ValueError(f"Bundled model fragment checksum mismatch: {expected}")
            chunks.append(chunk)
        raw = b"".join(chunks)
    if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Bundled {dimension}D model checksum mismatch; extract/install the package again")
    probe = SlotProbe.load(io.BytesIO(raw))
    if (probe.dimension, probe.hidden_size, probe.rank, probe.n_slots, probe.layer, probe.window_size) != (
            dimension, 5120, 512, 12, 35, 4):
        raise ValueError(f"Unexpected bundled {dimension}D model configuration")
    return probe


def probe_for_dataset(dataset: str) -> SlotProbe:
    """Use original frozen heads; 2D positive control reads only the x head.

    Positive controls here measure transfer of the original probes. They are
    separate from fitting new heads on positive-control training data.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    probe = load_pretrained(1 if dataset.endswith("1d") else 2)
    if dataset == "positive_control/2d":
        return SlotProbe(probe.basis, probe.weights[:1], layer=probe.layer,
                         window_size=probe.window_size,
                         fit_info={**probe.fit_info, "evaluation_axes": ["x"]})
    return probe
