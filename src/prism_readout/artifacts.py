"""Load the archived readers or export their small, self-contained bundles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .reader import RelationReadout


_FORMAT = "prism-relation-readout"
_VERSION = 1
_PRETRAINED = {
    1: (
        "outputs/relation_gradient_rank_expansion_20260919/gradient_basis.npy",
        "outputs/gradient_position_window_20260921/models/answer_pre__gradient512__w4.npz",
        "answer_pre__gradient512__w4",
        ("W",),
    ),
    2: (
        "outputs/relation_2d_tuning_20260924/basis.npy",
        "outputs/relation_2d_tuning_20260924/models/gradient512__answer_pre_w4__lambda0.0001.npz",
        "gradient512__answer_pre_w4__lambda0.0001",
        ("Wx", "Wy"),
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _integer(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _reject_constant(value: str):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def load_pretrained(dimension: int, root: str | Path | None = None) -> RelationReadout:
    """Load bundled L35/W4/gradient512 weights, or an explicit legacy checkout.

    Without root, load the released prism_slot_probe model fragments.
    With root, read the legacy source arrays from that directory.
    The original artifacts are read only; neither training nor model loading
    is performed. The basis, rather than the original absolute paths, travels
    with an exported bundle.
    """
    _integer(dimension, "dimension", minimum=1)
    if dimension not in _PRETRAINED:
        raise ValueError("dimension must be 1 or 2")
    if root is None:
        from prism_slot_probe import load_pretrained as load_slot_probe

        probe = load_slot_probe(dimension)
        return RelationReadout(
            probe.basis, probe.weights, layer=probe.layer,
            window_size=probe.window_size,
            model_id=probe.fit_info["model_id"], source=probe.fit_info,
        )
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    basis_name, head_name, model_id, keys = _PRETRAINED[dimension]
    basis_path, head_path = root / basis_name, root / head_name
    for path in (basis_path, head_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Pretrained artifact not found: {path}. Pass the PRISM checkout "
                "as root, or load an exported bundle."
            )
    basis = np.load(basis_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(basis, np.ndarray) or basis.ndim != 2:
        raise ValueError("Pretrained basis must be a two-dimensional NPY array")
    if basis.shape[0] != 5120 or basis.shape[1] < 512:
        raise ValueError(f"Unexpected pretrained basis shape: {basis.shape}")
    if dimension == 2 and basis.shape[1] != 512:
        raise ValueError(f"Unexpected 2D pretrained basis shape: {basis.shape}")
    with np.load(head_path, allow_pickle=False) as saved:
        weights = np.stack([saved[key] for key in keys])
    if weights.shape != (dimension, 512, 12):
        raise ValueError(f"Unexpected pretrained head shape: {weights.shape}")
    source = {
        "kind": "prism-pretrained",
        "backbone": "Qwen3.8-27B",
        "basis": {"path": basis_name, "sha256": _sha256(basis_path)},
        "head": {"path": head_name, "sha256": _sha256(head_path)},
        "basis_columns": [0, 512],
        "regularization": 0.001 if dimension == 1 else 0.0001,
    }
    return RelationReadout(
        basis[:, :512], weights, layer=35, window_size=4,
        model_id=model_id, source=source,
    )


def export_bundle(reader: RelationReadout, directory: str | Path) -> Path:
    """Write metadata and two NPY arrays into a new directory.

    An existing directory is never replaced, even if it is empty. Array hashes
    detect accidental corruption; they are not an authenticity signature.
    """
    directory = Path(directory)
    # Validate serializability before reserving or writing the destination.
    source = json.loads(json.dumps(reader.source, allow_nan=False))
    metadata = {
        "format": _FORMAT,
        "version": _VERSION,
        "dimension": reader.dimension,
        "layer": reader.layer,
        "window_size": reader.window_size,
        "model_id": reader.model_id,
        "hidden_size": reader.hidden_size,
        "rank": reader.rank,
        "n_slots": reader.n_slots,
        "shapes": {
            "basis": list(reader.basis.shape),
            "weights": list(reader.weights.shape),
        },
        "source": source,
        "files": {},
    }
    directory.mkdir(parents=True, exist_ok=False)
    try:
        for name, array in (("basis", reader.basis), ("weights", reader.weights)):
            path = directory / f"{name}.npy"
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            metadata["files"][name] = {
                "path": path.name, "sha256": _sha256(path),
            }
        with (directory / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except BaseException:
        shutil.rmtree(directory)
        raise
    return directory


def load_bundle(directory: str | Path) -> RelationReadout:
    """Load and verify a portable bundle using only its local files."""
    directory = Path(directory)
    with (directory / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream, parse_constant=_reject_constant)
    if not isinstance(metadata, dict):
        raise ValueError("Bundle metadata must be a JSON object")
    if metadata.get("format") != _FORMAT or type(metadata.get("version")) is not int or metadata["version"] != _VERSION:
        raise ValueError("Unsupported PRISM bundle format or version")
    dimension = _integer(metadata.get("dimension"), "dimension", minimum=1)
    if dimension not in (1, 2):
        raise ValueError("Bundle dimension must be 1 or 2")
    layer = _integer(metadata.get("layer"), "layer")
    window_size = _integer(metadata.get("window_size"), "window_size", minimum=1)
    hidden_size = _integer(metadata.get("hidden_size"), "hidden_size", minimum=1)
    rank = _integer(metadata.get("rank"), "rank", minimum=1)
    n_slots = _integer(metadata.get("n_slots"), "n_slots", minimum=1)
    if not isinstance(metadata.get("model_id"), str):
        raise ValueError("Bundle model_id must be a string")
    if not isinstance(metadata.get("source"), dict):
        raise ValueError("Bundle source must be a JSON object")
    expected_shapes = {"basis": [hidden_size, rank], "weights": [dimension, rank, n_slots]}
    if metadata.get("shapes") != expected_shapes:
        raise ValueError("Bundle shapes disagree with metadata dimensions")
    files = metadata.get("files")
    if not isinstance(files, dict) or set(files) != {"basis", "weights"}:
        raise ValueError("Bundle must specify basis and weights files")
    arrays = {}
    for name in ("basis", "weights"):
        record = files[name]
        if not isinstance(record, dict) or record.get("path") != f"{name}.npy":
            raise ValueError(f"Bundle {name} path must be {name}.npy")
        path = directory / f"{name}.npy"
        if path.is_symlink():
            raise ValueError(f"Bundle {name} must be a local file, not a symlink")
        if _sha256(path) != record.get("sha256"):
            raise ValueError(f"Bundle checksum mismatch: {name}.npy")
        array = np.load(path, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            if hasattr(array, "close"):
                array.close()
            raise ValueError(f"Bundle {name} must be an NPY array")
        if list(array.shape) != expected_shapes[name]:
            raise ValueError(f"Bundle {name} shape disagrees with metadata")
        arrays[name] = array
    return RelationReadout(
        arrays["basis"], arrays["weights"], layer=layer,
        window_size=window_size, model_id=metadata["model_id"],
        source=metadata["source"],
    )
