"""The user cache adapter must preserve row order and absolute token positions."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "prepare_features", Path(__file__).resolve().parents[1] / "examples/prepare_features.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_prepare_multiple_calls_offsets_bf16_and_query_order(tmp_path):
    hidden = np.arange(12, dtype=np.float32).reshape(6, 2)
    bits = (hidden.view(np.uint32) >> 16).astype(np.uint16)
    np.save(tmp_path / "a.npy", bits)
    np.save(tmp_path / "b.npy", np.tile([8., -6.], (4, 1)))
    rows = [{"call_id": "b", "answer_position": 4},
            {"call_id": "a", "answer_position": 14},
            {"call_id": "a", "answer_position": 15}]
    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps(rows))
    index = {"a": {"path": "a.npy", "hidden_offset": 10}, "b": {"path": "b.npy"}}
    target = tmp_path / "prepared"
    assert prepare.prepare_split(queries, index, tmp_path, target, hidden_size=2) == 3
    np.testing.assert_array_equal(np.load(target / "means.npy"), [[8., -6.], [3., 4.], [5., 6.]])
    assert (target / "queries.json").read_bytes() == queries.read_bytes()
    with pytest.raises(FileExistsError):
        prepare.prepare_split(queries, index, tmp_path, target, hidden_size=2)


def test_prepare_missing_cache_and_short_window_are_errors(tmp_path):
    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps([{"call_id": "a", "answer_position": 3}]))
    with pytest.raises(ValueError, match="Missing hidden"):
        prepare.prepare_split(queries, {}, tmp_path, tmp_path / "missing", hidden_size=2)
    assert not (tmp_path / "missing").exists()
    np.save(tmp_path / "a.npy", np.zeros((4, 2)))
    with pytest.raises(ValueError, match="short window"):
        prepare.prepare_split(queries, {"a": {"path": "a.npy"}}, tmp_path,
                              tmp_path / "short", hidden_size=2)


def test_prepare_test_only_does_not_require_training_caches(tmp_path, monkeypatch):
    source = tmp_path / "source"
    queries_folder = source / "data/original/1d/test"
    queries_folder.mkdir(parents=True)
    rows = [dict(call_id="c0", answer_position=104, a_slot=0, b_slot=1,
                 unit_id="u", trajectory_id="t", label="RIGHT")]
    (queries_folder / "queries.json").write_text(json.dumps(rows))
    np.save(tmp_path / "hidden.npy", np.ones((4, 5120)))
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"c0": {"path": "hidden.npy", "hidden_offset": 100}}))
    target = tmp_path / "prepared"
    monkeypatch.setattr(prepare, "__file__", str(source / "examples/prepare_features.py"))
    monkeypatch.setattr(sys, "argv", ["prepare_features", "--dataset", "original/1d",
                                     "--split", "test", "--hidden-index", str(index),
                                     "--output", str(target)])
    prepare.main()
    assert set(p.name for p in target.iterdir()) == {"test", "features.json"}
    np.testing.assert_array_equal(np.load(target / "test/means.npy"), np.ones((1, 5120)))
