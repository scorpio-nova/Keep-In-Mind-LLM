"""Fixed-basis, shared-slot Logistic probes for one or two spatial axes."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .data import QueryBatch, _strings, hierarchical_weights, labels_to_signs, numeric_hidden


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    result = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _slots(batch, count, n_slots):
    result = []
    for name in ("a_slots", "b_slots"):
        value = np.asarray(getattr(batch, name))
        if (value.shape != (count,) or value.dtype.kind not in "iu"
                or np.any(value < 0) or np.any(value >= n_slots)):
            raise ValueError(f"{name} must contain one valid integer slot per row")
        result.append(value.astype(np.int64, copy=False))
    if np.any(result[0] == result[1]):
        raise ValueError("A and B must be distinct slots")
    return result


@dataclass(frozen=True)
class Prediction:
    """Query-ordered scores [N,D], labels [N], and slot scores [N,D,S]."""

    scores: np.ndarray
    labels: np.ndarray
    slot_scores: np.ndarray


class SlotProbe:
    """Frozen U[H,R] and W[D,R,S]; x is rightward and y is upward.

    Scores are A minus B. No input centering, scaling, intercept, or learned
    threshold is applied. Slot indices refer to the original object roster.
    """

    def __init__(self, basis, weights, *, window_size=4, layer=35, fit_info=None):
        self.basis, self.weights = _array(basis, "basis"), _array(weights, "weights")
        if (self.basis.ndim != 2 or min(self.basis.shape) < 1
                or self.basis.shape[1] > self.basis.shape[0]):
            raise ValueError("basis must have shape [hidden_size, rank], 1 <= rank <= hidden_size")
        if (self.weights.ndim != 3 or self.weights.shape[0] not in (1, 2)
                or self.weights.shape[1] != self.basis.shape[1] or self.weights.shape[2] < 2):
            raise ValueError("weights must have shape [1 or 2, rank, n_slots >= 2]")
        self.window_size = _integer(window_size, "window_size")
        self.layer = _integer(layer, "layer", 0)
        if fit_info is not None and not isinstance(fit_info, dict):
            raise ValueError("fit_info must be a dictionary")
        self.fit_info = json.loads(json.dumps(fit_info or {}, allow_nan=False))
        self.basis.setflags(write=False)
        self.weights.setflags(write=False)

    @property
    def dimension(self):
        return self.weights.shape[0]

    @property
    def n_slots(self):
        return self.weights.shape[2]

    @property
    def hidden_size(self):
        return self.basis.shape[0]

    @property
    def rank(self):
        return self.basis.shape[1]

    def predict(self, batch: QueryBatch) -> Prediction:
        """Predict from already pooled [N,H] hidden states in a QueryBatch."""
        hidden = numeric_hidden(batch.hidden_means)
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_size:
            raise ValueError("hidden_means must have shape [N, hidden_size]")
        a, b = _slots(batch, len(hidden), self.n_slots)
        with np.errstate(over="ignore", invalid="ignore"):
            projected = hidden @ self.basis
            slots = np.stack([projected @ head for head in self.weights], axis=1)
            rows = np.arange(len(hidden))
            scores = slots[rows, :, a] - slots[rows, :, b]
        if not np.isfinite(slots).all() or not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores; check input and parameter scales")
        if self.dimension == 1:
            labels = np.where(scores[:, 0] >= 0, "RIGHT", "LEFT")
        else:
            labels = np.char.add(np.where(scores[:, 1] >= 0, "N", "S"),
                                 np.where(scores[:, 0] >= 0, "E", "W"))
        return Prediction(scores, labels, slots)

    def save(self, path: str | Path):
        """Write a self-contained NPZ; existing destinations are not overwritten."""
        metadata = json.dumps(dict(format="prism-slot-probe", version=1,
                                   window_size=self.window_size, layer=self.layer,
                                   fit_info=self.fit_info), allow_nan=False)
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, basis=self.basis, weights=self.weights,
                                metadata=np.asarray(metadata))

    @classmethod
    def load(cls, path: str | Path) -> "SlotProbe":
        """Load only local numeric arrays and JSON metadata; never enable pickle."""
        def reject_constant(value):
            raise ValueError(f"Nonfinite JSON value: {value}")

        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != {"basis", "weights", "metadata"}:
                raise ValueError("Expected basis, weights, and metadata in probe NPZ")
            raw = saved["metadata"]
            if raw.shape != () or raw.dtype.kind != "U":
                raise ValueError("metadata must be a scalar JSON string")
            metadata = json.loads(raw.item(), parse_constant=reject_constant)
            if (not isinstance(metadata, dict)
                    or set(metadata) != {"format", "version", "window_size", "layer", "fit_info"}
                    or metadata["format"] != "prism-slot-probe"
                    or type(metadata["version"]) is not int or metadata["version"] != 1):
                raise ValueError("Unsupported probe format or version")
            return cls(saved["basis"], saved["weights"], window_size=metadata["window_size"],
                       layer=metadata["layer"], fit_info=metadata["fit_info"])


def _contrasts(n_slots):
    """Orthonormal Helmert basis; removes only the common-slot direction."""
    basis = np.zeros((n_slots, n_slots - 1))
    for j in range(n_slots - 1):
        divisor = np.sqrt((j + 1) * (j + 2))
        basis[:j + 1, j] = 1. / divisor
        basis[j + 1, j] = -(j + 1) / divisor
    return basis


def fit_probe(batch: QueryBatch, basis, *, n_slots=12, dimension=1,
              window_size=4, layer=35, regularization=None) -> SlotProbe:
    """Fit one fixed configuration on training data supplied by the caller.

    Loss is sum(alpha * softplus(-y * score)) + lambda * ||W||^2. Observation
    weights are equal unit -> trajectory -> query mass. U stays frozen.
    """
    from scipy.optimize import minimize
    from scipy.special import expit

    dimension = _integer(dimension, "dimension")
    n_slots = _integer(n_slots, "n_slots", 2)
    if dimension not in (1, 2):
        raise ValueError("dimension must be 1 or 2")
    basis = _array(basis, "basis")
    if basis.ndim != 2:
        raise ValueError("basis must be a matrix")
    probe = SlotProbe(basis, np.zeros((dimension, basis.shape[1], n_slots)),
                      window_size=window_size, layer=layer)
    hidden = numeric_hidden(batch.hidden_means)
    if hidden.ndim != 2 or hidden.shape[1] != probe.hidden_size or not len(hidden):
        raise ValueError("Training hidden_means must be nonempty [N, hidden_size]")
    a, b = _slots(batch, len(hidden), n_slots)
    if batch.labels is None:
        raise ValueError("Training requires labels")
    labels = labels_to_signs(batch.labels, dimension)
    if labels.shape != (len(hidden), dimension):
        raise ValueError("Training requires one label per hidden row")
    alpha = hierarchical_weights(batch.unit_ids, batch.trajectory_ids)
    if alpha.shape != (len(hidden),):
        raise ValueError("Training group IDs must match hidden rows")
    if isinstance(regularization, (bool, np.bool_)):
        raise ValueError("regularization must be a positive real number")
    lam = (0.001 if dimension == 1 else 0.0001) if regularization is None else float(regularization)
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("regularization must be finite and positive")
    features = hidden @ basis
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite projected training features")
    contrasts = _contrasts(n_slots)
    pairs = contrasts[a] - contrasts[b]
    heads, diagnostics = [], []
    for axis in range(dimension):
        y = labels[:, axis]

        def objective(flat):
            theta = flat.reshape(probe.rank, n_slots - 1)
            scores = np.einsum("ij,ij->i", features @ theta, pairs)
            loss = float(alpha @ np.logaddexp(0., -y * scores) + lam * (flat @ flat))
            derivative = -alpha * y * expit(-y * scores)
            gradient = features.T @ (derivative[:, None] * pairs) + 2. * lam * theta
            if not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite Logistic objective or gradient")
            return loss, gradient.ravel()

        current = np.zeros(probe.rank * (n_slots - 1))
        iterations = 0
        for ftol in (1e-13, 0.):
            remaining = 8000 - iterations
            if remaining < 1:
                break
            result = minimize(objective, current, method="L-BFGS-B", jac=True,
                              options=dict(maxiter=remaining, gtol=1e-7, ftol=ftol,
                                           maxls=60, maxcor=30))
            current = result.x
            iterations += int(result.nit)
            _, gradient = objective(current)
            if not result.success or float(gradient @ gradient / (4. * lam)) <= 1e-8:
                break
        head = current.reshape(probe.rank, n_slots - 1) @ contrasts.T
        head -= head.mean(axis=1, keepdims=True)
        loss, gradient = objective((head @ contrasts).ravel())
        gap = float(gradient @ gradient / (4. * lam))
        if not result.success or gap > 1e-8:
            raise RuntimeError(f"Axis {axis} did not converge: {result.message}; objective gap bound={gap:g}")
        heads.append(head)
        diagnostics.append(dict(iterations=iterations, objective=loss, objective_gap_upper_bound=gap))
    return SlotProbe(basis, np.stack(heads), window_size=window_size, layer=layer,
                     fit_info=dict(regularization=lam, axes=diagnostics))


def gradient_basis(gradients, unit_ids, rank=512):
    """Build train-only U from raw gradients [M,H] or axis gradients [2,M,H].

    Each axis uses equal units, then equal rows within each unit. For two axes,
    diagonalize (Cx/trace(Cx) + Cy/trace(Cy))/2. Rows are never centered or
    normalized. The caller supplies model gradients and excludes heldout data.
    """
    from scipy.linalg import eigh

    values = _array(gradients, "gradients")
    if values.ndim == 2:
        values = values[None, :, :]
    if values.ndim != 3 or values.shape[0] not in (1, 2) or min(values.shape) < 1:
        raise ValueError("gradients must have shape [M,H] or [1 or 2,M,H]")
    rank = _integer(rank, "rank")
    if rank > values.shape[2]:
        raise ValueError("rank cannot exceed the hidden dimension")
    ids = _strings(unit_ids, "unit_ids", values.shape[1])
    units = np.unique(ids)
    covariance = np.zeros((values.shape[2], values.shape[2]))
    for axis in values:
        moment = np.zeros_like(covariance)
        for unit in units:
            rows = axis[ids == unit]
            moment += (rows.T @ rows) / (len(units) * len(rows))
        trace = float(np.trace(moment))
        if not np.isfinite(moment).all() or not np.isfinite(trace) or trace <= 0:
            raise ValueError("Each gradient axis must have finite positive energy")
        covariance += moment if len(values) == 1 else moment / trace / 2.
    covariance = (covariance + covariance.T) * .5
    eigenvalues, basis = eigh(covariance, subset_by_index=(len(covariance) - rank, len(covariance) - 1))
    if eigenvalues[0] <= eigenvalues[-1] * len(covariance) * np.finfo(np.float64).eps:
        raise ValueError("Requested rank exceeds the numerical gradient rank")
    basis = basis[:, ::-1].copy()
    for j in range(rank):
        if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    return basis
