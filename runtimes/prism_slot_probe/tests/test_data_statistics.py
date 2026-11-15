import json
from types import SimpleNamespace

import numpy as np
import pytest

from prism_slot_probe.data import (
    QueryBatch, hierarchical_weights, labels_to_signs, load_dataset,
    numeric_hidden, object_slots, validate_splits, window_means,
)
from prism_slot_probe.statistics import evaluate


def batch(labels=("RIGHT",) * 5):
    return QueryBatch(np.zeros((5, 2)), [0] * 5, [1] * 5,
                      ["u1"] * 4 + ["u2"], ["t1"] * 3 + ["t2", "t3"], labels)


def test_hierarchy_gives_equal_units_then_trajectories_then_queries():
    data = batch()
    weights = hierarchical_weights(data.unit_ids, data.trajectory_ids)
    np.testing.assert_allclose(weights, [1 / 12, 1 / 12, 1 / 12, 1 / 4, 1 / 2])
    prediction = SimpleNamespace(scores=np.array([[1.], [1.], [1.], [-1.], [-1.]]),
                                 labels=["RIGHT"] * 3 + ["LEFT"] * 2)
    report = evaluate(data, prediction)
    assert report["micro"] == 3 / 5
    assert report["trajectory_macro"] == 1 / 3
    assert report["unit_macro"] == 1 / 4
    assert report["per_unit"] == {"u1": .5, "u2": 0.}
    assert report["n_correct"] == 3
    json.dumps(report, allow_nan=False)


def test_joint_requires_both_axes_and_zero_is_positive():
    data = QueryBatch(np.zeros((3, 2)), [0] * 3, [1] * 3,
                      ["u"] * 3, ["t"] * 3, ["NE", "NW", "SE"])
    prediction = SimpleNamespace(scores=np.array([[0., 0.], [1., 1.], [1., 1.]]),
                                 labels=["NE"] * 3)
    report = evaluate(data, prediction)
    assert report["micro"] == 1 / 3
    assert report["axis_accuracy"] == {"x": 2 / 3, "y": 2 / 3}
    prediction.labels = ["SW"] * 3
    with pytest.raises(ValueError, match="signs"):
        evaluate(data, prediction)


def test_windows_use_absolute_exclusive_answer_and_decode_bf16():
    hidden = np.arange(12, dtype=np.float32).reshape(6, 2)
    bits = (hidden.view(np.uint32) >> 16).astype(np.uint16)
    np.testing.assert_array_equal(numeric_hidden(bits), hidden)
    np.testing.assert_array_equal(window_means(bits, [14, 16], hidden_offset=10),
                                  [[3., 4.], [7., 8.]])
    for position in (13, 17):
        with pytest.raises(ValueError, match="short window"):
            window_means(bits, [position], hidden_offset=10)
    with pytest.raises(ValueError):
        window_means(bits, [14.], hidden_offset=10)
    with pytest.raises(ValueError, match="finite"):
        numeric_hidden([[float("nan")]])


def test_file_contract_and_split_leakage(tmp_path):
    np.save(tmp_path / "means.npy", np.zeros((2, 3), dtype=np.float32))
    records = [{"unit_id": "u", "trajectory_id": "t", "a_slot": 0,
                "b_slot": 1, "label": label} for label in ("LEFT", "RIGHT")]
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(records))
    data = load_dataset(tmp_path / "means.npy", path)
    assert data.hidden_means.dtype == np.float64
    np.testing.assert_array_equal(labels_to_signs(data.labels, 1), [[-1], [1]])
    with pytest.raises(ValueError, match="split"):
        validate_splits(train=data, test=data)
    del records[0]["label"]
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="every query"):
        load_dataset(tmp_path / "means.npy", path)


def test_slots_preserve_roster_and_invalid_metadata_is_rejected():
    a, b = object_slots(["Zoe", "Amy", "Bo"], [("Bo", "Zoe"), ("Zoe", "Amy")])
    np.testing.assert_array_equal(a, [2, 0])
    np.testing.assert_array_equal(b, [0, 1])
    for args in ((["Zoe", "Zoe"], [("Zoe", "Zoe")]),
                 (["Zoe", "Amy"], [("Zoe", "Bo")])):
        with pytest.raises(ValueError):
            object_slots(*args)
    with pytest.raises(ValueError, match="label set"):
        batch(["RIGHT", "RIGHT", "NE", "NE", "NE"])
    with pytest.raises(ValueError, match="one unit"):
        hierarchical_weights(["u1", "u2"], ["t", "t"])
    with pytest.raises(ValueError, match="integer"):
        QueryBatch(np.zeros((1, 2)), [True], [1], ["u"], ["t"])
    with pytest.raises(ValueError, match="strings"):
        QueryBatch(np.zeros((2, 2)), [0, 0], [1, 1], ["u", 2], ["t1", "t2"])
    with pytest.raises(ValueError, match="nonempty"):
        evaluate(QueryBatch(np.empty((0, 2)), [], [], [], [], []), None)
