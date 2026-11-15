"""Accuracy statistics; every supplied query remains in the denominator."""
from __future__ import annotations

import numpy as np

from .data import QueryBatch, _groups, labels_to_signs


def evaluate(batch: QueryBatch, prediction) -> dict:
    """Report joint accuracy and x/y micro accuracy using aligned predictions.

    Unit macro first averages queries inside trajectories, then trajectories
    inside units, then units. It is not class-balanced accuracy.
    """
    count = len(batch.hidden_means)
    if count == 0 or batch.labels is None:
        raise ValueError("Evaluation requires a nonempty labeled batch")
    scores = np.asarray(prediction.scores)
    if scores.ndim != 2 or scores.shape[0] != count or scores.shape[1] not in (1, 2):
        raise ValueError("Prediction scores must have shape [N, 1 or 2]")
    if scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite floating point values")
    dimension = scores.shape[1]
    truth = labels_to_signs(batch.labels, dimension)
    predicted = labels_to_signs(prediction.labels, dimension)
    if predicted.shape != truth.shape:
        raise ValueError("Predictions must have one label per query")
    if not np.array_equal(predicted, np.where(scores >= 0, 1, -1)):
        raise ValueError("Prediction labels disagree with score signs")
    axes_correct = predicted == truth
    correct = axes_correct.all(axis=1)
    groups = _groups(batch.unit_ids, batch.trajectory_ids)
    per_unit, trajectory_values = {}, []
    for unit, trajectories in groups.items():
        values = [float(correct[indices].mean()) for indices in trajectories.values()]
        trajectory_values.extend(values)
        per_unit[unit] = float(np.mean(values))
    return {
        "n_queries": count, "n_units": len(groups), "n_trajectories": len(trajectory_values),
        "n_correct": int(correct.sum()), "micro": float(correct.mean()),
        "trajectory_macro": float(np.mean(trajectory_values)),
        "unit_macro": float(np.mean(list(per_unit.values()))),
        "axis_accuracy": {axis: float(axes_correct[:, index].mean())
                          for index, axis in enumerate(("x", "y")[:dimension])},
        "per_unit": per_unit,
    }
