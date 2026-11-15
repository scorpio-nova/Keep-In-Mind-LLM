"""Small array/JSON data contract for the slot probe. All rows stay aligned."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


def numeric_hidden(values) -> np.ndarray:
    """Convert floating states or raw uint16 BF16 bits to finite float64."""
    values = np.asarray(values)
    if values.dtype == np.uint16:
        values = (values.astype(np.uint32) << 16).view(np.float32)
    elif values.dtype.kind != "f":
        raise ValueError("Hidden states must be floating point or uint16 BF16 bits")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Hidden states must be finite")
    return values


def _indices(values, name: str, count: int | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or (count is not None and len(values) != count):
        raise ValueError(f"{name} must be a one-dimensional array with one entry per row")
    if values.size == 0:
        return np.empty(0, dtype=np.int64)
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
           or not 0 <= value <= np.iinfo(np.int64).max for value in values):
        raise ValueError(f"{name} must contain nonnegative integer indices")
    return values.astype(np.int64, copy=False)


def _strings(values, name: str, count: int | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or (count is not None and len(values) != count):
        raise ValueError(f"{name} must have one string per row")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must contain nonempty strings")
    return values.astype(str)


def labels_to_signs(labels, dimension: int) -> np.ndarray:
    """Map labels to ±1 with axis order x (right), y (up)."""
    if (isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, (int, np.integer))
            or dimension not in (1, 2)):
        raise ValueError("dimension must be 1 or 2")
    labels = _strings(labels, "labels")
    mapping = ({"LEFT": (-1,), "RIGHT": (1,)} if dimension == 1 else
               {"NE": (1, 1), "NW": (-1, 1), "SE": (1, -1), "SW": (-1, -1)})
    if any(label not in mapping for label in labels):
        raise ValueError(f"Labels must belong to the {dimension}D label set")
    return np.asarray([mapping[label] for label in labels], dtype=np.int8).reshape(len(labels), dimension)


def _groups(unit_ids, trajectory_ids):
    units = _strings(unit_ids, "unit_ids")
    trajectories = _strings(trajectory_ids, "trajectory_ids", len(units))
    groups, owners = {}, {}
    for index, (unit, trajectory) in enumerate(zip(units, trajectories)):
        if trajectory in owners and owners[trajectory] != unit:
            raise ValueError("Each trajectory_id must belong to exactly one unit_id")
        owners[trajectory] = unit
        groups.setdefault(str(unit), {}).setdefault(str(trajectory), []).append(index)
    return groups


def hierarchical_weights(unit_ids, trajectory_ids) -> np.ndarray:
    """Give equal mass to units, then trajectories, then queries (sum = 1)."""
    groups = _groups(unit_ids, trajectory_ids)
    if not groups:
        raise ValueError("At least one query is required")
    weights = np.empty(len(unit_ids), dtype=np.float64)
    for trajectories in groups.values():
        for indices in trajectories.values():
            weights[indices] = 1.0 / (len(groups) * len(trajectories) * len(indices))
    return weights


@dataclass
class QueryBatch:
    """One row per query; means [N,H], slots/IDs/optional labels [N]."""

    hidden_means: np.ndarray
    a_slots: np.ndarray
    b_slots: np.ndarray
    unit_ids: np.ndarray
    trajectory_ids: np.ndarray
    labels: np.ndarray | None = None

    def __post_init__(self):
        self.hidden_means = numeric_hidden(self.hidden_means)
        if self.hidden_means.ndim != 2 or self.hidden_means.shape[1] < 1:
            raise ValueError("hidden_means must have shape [N, hidden_size > 0]")
        count = len(self.hidden_means)
        self.a_slots = _indices(self.a_slots, "a_slots", count)
        self.b_slots = _indices(self.b_slots, "b_slots", count)
        if np.any(self.a_slots == self.b_slots):
            raise ValueError("Object A and B must occupy different slots")
        self.unit_ids = _strings(self.unit_ids, "unit_ids", count)
        self.trajectory_ids = _strings(self.trajectory_ids, "trajectory_ids", count)
        _groups(self.unit_ids, self.trajectory_ids)
        if self.labels is not None:
            self.labels = _strings(self.labels, "labels", count)
            dimension = 1 if set(self.labels).issubset({"LEFT", "RIGHT"}) else 2
            labels_to_signs(self.labels, dimension)


def window_means(hidden, answer_positions, window_size=4, hidden_offset=0) -> np.ndarray:
    """Mean exact [p-window_size, p) windows; p is an absolute token index."""
    for value, name, minimum in ((window_size, "window_size", 1), (hidden_offset, "hidden_offset", 0)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    hidden = np.asarray(hidden)
    if hidden.ndim != 2 or hidden.shape[1] < 1:
        raise ValueError("hidden must have shape [T, hidden_size > 0]")
    positions = _indices(answer_positions, "answer_positions") - hidden_offset
    if np.any(positions < window_size) or np.any(positions > len(hidden)):
        raise ValueError("Answer position is outside the sequence or has a short window")
    indices = positions[:, None] + np.arange(-window_size, 0)
    return numeric_hidden(hidden[indices]).mean(axis=1)


def object_slots(objects, pairs, n_slots=12):
    """Resolve names using the original roster order, never a spatial sort."""
    if isinstance(n_slots, (bool, np.bool_)) or not isinstance(n_slots, (int, np.integer)) or n_slots < 2:
        raise ValueError("n_slots must be an integer >= 2")
    objects = _strings(objects, "objects")
    if not 2 <= len(objects) <= n_slots or len(set(objects)) != len(objects):
        raise ValueError("Roster must contain 2..n_slots distinct names")
    lookup = {name: index for index, name in enumerate(objects)}
    a, b = [], []
    for pair in pairs:
        pair = _strings(pair, "pair", 2)
        if any(name not in lookup for name in pair):
            raise ValueError("Each pair must contain two known object names")
        if pair[0] == pair[1]:
            raise ValueError("Object A and B must be different")
        a.append(lookup[pair[0]])
        b.append(lookup[pair[1]])
    return np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)


def load_dataset(means_path, queries_path) -> QueryBatch:
    """Read one NPY means array and a JSON list of aligned query records."""
    means = np.load(means_path, allow_pickle=False)
    if not isinstance(means, np.ndarray):
        means.close()
        raise ValueError("means_path must contain a single NPY array")
    rows = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    required = ("a_slot", "b_slot", "unit_id", "trajectory_id")
    if not isinstance(rows, list) or any(not isinstance(row, dict) or not set(required) <= row.keys() for row in rows):
        raise ValueError("queries must be a JSON list with a_slot, b_slot, unit_id, trajectory_id")
    labeled = ["label" in row for row in rows]
    if any(labeled) and not all(labeled):
        raise ValueError("Provide labels for every query or for none")
    return QueryBatch(means, *[[row[key] for row in rows] for key in required],
                      labels=[row["label"] for row in rows] if any(labeled) else None)


def validate_splits(**datasets) -> None:
    """Reject units or trajectories that appear in more than one split."""
    units, trajectories = {}, {}
    for split, batch in datasets.items():
        for identifiers, seen, name in ((batch.unit_ids, units, "unit"),
                                        (batch.trajectory_ids, trajectories, "trajectory")):
            for identifier in identifiers:
                if identifier in seen and seen[identifier] != split:
                    raise ValueError(f"{name} {identifier!r} crosses split boundaries")
                seen[identifier] = split
