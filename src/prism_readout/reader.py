# SPDX-License-Identifier: MIT
"""Frozen 1D/2D slot readouts, independent of the experiment runners.

All calculations use float64, in the original order: window mean, projection,
slot head, then A minus B. Scores are signed margins, not probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def decode_bf16(bits: np.ndarray) -> np.ndarray:
    """Decode the uint16 bit patterns used by PRISM's BF16 capture files."""
    bits = np.asarray(bits)
    if bits.dtype != np.uint16:
        raise ValueError("BF16 bit patterns must have dtype uint16")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _numeric_hidden(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.dtype == np.uint16:
        values = decode_bf16(values)
    elif values.dtype.kind != "f":
        raise ValueError("Hidden states must be floating point or uint16 BF16 bits")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Hidden states must be finite (no NaN or Inf)")
    return values


def _integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _indices(values, name: str, count: int | None = None) -> np.ndarray:
    result = np.asarray(values)
    # An empty Python list has float dtype, but denotes a valid empty request.
    if result.ndim == 1 and result.size == 0:
        result = np.empty(0, dtype=np.int64)
    if result.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer indices")
    if result.ndim == 0 and count is not None:
        result = np.full(count, result.item(), dtype=result.dtype)
    if result.ndim != 1 or (count is not None and len(result) != count):
        raise ValueError(f"{name} must have one index per query")
    if result.size and (np.any(result < 0) or np.any(result > np.iinfo(np.int64).max)):
        raise ValueError(f"{name} contains an invalid index")
    return result.astype(np.int64, copy=False)


@dataclass(frozen=True)
class ReadoutResult:
    """Arrays in query order: scores [N,D], labels [N], slots [N,D,S]."""

    scores: np.ndarray
    labels: np.ndarray
    slot_scores: np.ndarray


class RelationReadout:
    """A frozen gradient-subspace readout for one or two spatial axes.

    ``basis`` has shape [hidden_size, rank]; ``weights`` has shape
    [dimension, rank, n_slots]. Axis order is x (right), then y (up).
    Object slots always refer to the supplied scenario's original roster.
    No sorting, normalization, intercept, or threshold fitting is performed.
    """

    def __init__(self, basis, weights, *, layer=35, window_size=4,
                 model_id="", source=None):
        raw_basis, raw_weights = np.asarray(basis), np.asarray(weights)
        if raw_basis.dtype.kind != "f" or raw_weights.dtype.kind != "f":
            raise ValueError("Basis and weights must be floating point")
        self.basis = np.array(raw_basis, dtype=np.float64, copy=True)
        self.weights = np.array(raw_weights, dtype=np.float64, copy=True)
        if self.basis.ndim != 2 or min(self.basis.shape) < 1:
            raise ValueError("Basis must have shape [hidden_size, rank]")
        if (self.weights.ndim != 3 or self.weights.shape[0] not in (1, 2)
                or self.weights.shape[1] != self.basis.shape[1]
                or self.weights.shape[2] < 2):
            raise ValueError("Weights must have shape [1 or 2, rank, n_slots >= 2]")
        if not np.isfinite(self.basis).all() or not np.isfinite(self.weights).all():
            raise ValueError("Basis and weights must be finite")
        self.layer = _integer(layer, "layer", 0)
        self.window_size = _integer(window_size, "window_size", 1)
        self.model_id = str(model_id)
        self.source = dict(source or {})
        self.basis.setflags(write=False)
        self.weights.setflags(write=False)

    @property
    def dimension(self):
        return self.weights.shape[0]

    @property
    def hidden_size(self):
        return self.basis.shape[0]

    @property
    def rank(self):
        return self.basis.shape[1]

    @property
    def n_slots(self):
        return self.weights.shape[2]

    def object_slots(self, objects: Sequence[str], pairs: Sequence[tuple[str, str]]):
        """Resolve name pairs without changing roster order; reject unknown names."""
        if (not 2 <= len(objects) <= self.n_slots
                or any(not isinstance(name, str) or not name for name in objects)
                or len(set(objects)) != len(objects)):
            raise ValueError("Roster must contain 2..n_slots distinct nonempty names")
        lookup = {name: i for i, name in enumerate(objects)}
        a, b = [], []
        for pair in pairs:
            if isinstance(pair, str) or len(pair) != 2:
                raise ValueError("Each object pair must contain two names")
            if pair[0] not in lookup or pair[1] not in lookup:
                raise ValueError(f"Unknown object pair: {pair!r}")
            if pair[0] == pair[1]:
                raise ValueError("Object A and B must be different")
            a.append(lookup[pair[0]])
            b.append(lookup[pair[1]])
        return np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)

    def score_slots(self, hidden_means) -> np.ndarray:
        """Score all slots from already pooled features [N, hidden_size]."""
        hidden = _numeric_hidden(hidden_means)
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_size:
            raise ValueError("Hidden means must have shape [N, hidden_size]")
        with np.errstate(over="ignore", invalid="ignore"):
            projected = hidden @ self.basis
            slots = np.stack([projected @ head for head in self.weights], axis=1)
        if not np.isfinite(slots).all():
            raise ValueError("Non-finite slot scores; check input and weight scales")
        return slots

    def read_means(self, hidden_means, a_slots, b_slots) -> ReadoutResult:
        """Read LEFT/RIGHT or NE/NW/SE/SW from precomputed window means."""
        slots = self.score_slots(hidden_means)
        a = _indices(a_slots, "a_slots", len(slots))
        b = _indices(b_slots, "b_slots", len(slots))
        if np.any(a >= self.n_slots) or np.any(b >= self.n_slots):
            raise ValueError("Object slot index is out of range")
        if np.any(a == b):
            raise ValueError("Object A and B must have different slots")
        rows = np.arange(len(slots))
        with np.errstate(over="ignore", invalid="ignore"):
            scores = slots[rows, :, a] - slots[rows, :, b]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite pair scores")
        if self.dimension == 1:
            labels = np.where(scores[:, 0] >= 0, "RIGHT", "LEFT")
        else:
            labels = np.char.add(np.where(scores[:, 1] >= 0, "N", "S"),
                                 np.where(scores[:, 0] >= 0, "E", "W"))
        return ReadoutResult(scores=scores, labels=labels, slot_scores=slots)

    def read_windows(self, hidden_windows, a_slots, b_slots) -> ReadoutResult:
        """Read exact answer-pre windows of shape [N, window_size, hidden_size]."""
        windows = _numeric_hidden(hidden_windows)
        if windows.ndim != 3 or windows.shape[1:] != (self.window_size, self.hidden_size):
            raise ValueError("Hidden windows must have shape [N, window_size, hidden_size]")
        return self.read_means(windows.mean(axis=1), a_slots, b_slots)

    def read_hidden(self, hidden_states, answer_positions, a_slots, b_slots,
                    *, hidden_offset=0) -> ReadoutResult:
        """Select [p-window_size, p) from a single block-output sequence.

        Positions are absolute token indices. ``hidden_offset`` is the absolute
        index of the first cached row. ``p`` may equal the sequence end when
        only an answer-free prefix is supplied. Short windows are rejected.
        """
        hidden = np.asarray(hidden_states)
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_size:
            raise ValueError("Hidden sequence must have shape [T, hidden_size]")
        if hidden.dtype.kind != "f" and hidden.dtype != np.uint16:
            raise ValueError("Hidden states must be floating point or uint16 BF16 bits")
        offset = _integer(hidden_offset, "hidden_offset", 0)
        positions = _indices(answer_positions, "answer_positions")
        local = positions - offset
        if np.any(local < self.window_size) or np.any(local > len(hidden)):
            raise ValueError("Answer position has a short window or is outside the hidden sequence")
        indices = local[:, None] + np.arange(-self.window_size, 0)
        return self.read_windows(hidden[indices], a_slots, b_slots)
