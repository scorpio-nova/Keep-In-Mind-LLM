"""Inference contracts and optional frozen-artifact regressions; CPU only."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from prism_readout.reader import RelationReadout, decode_bf16


ROOT = Path(__file__).resolve().parents[1]
INVALID = (TypeError, ValueError)


def geometry(axes=2):
    # The middle hidden coordinate is irrelevant. Slots 0/1 have opposite
    # coordinates, and slot 2 is the origin, making expected scores explicit.
    basis = np.array([[1., 0.], [0., 0.], [0., 1.]])
    weights = np.array([[[1., -1., 0.], [0., 0., 0.]],
                        [[0., 0., 0.], [1., -1., 0.]]])[:axes]
    return RelationReadout(basis, weights, layer=35, window_size=4,
                          model_id="manual_geometry")


def bf16_bits(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_manual_quadrants_and_slot_coordinates():
    reader = geometry()
    means = np.array([[2., 999., 3.], [-2., 999., 3.],
                      [2., 999., -3.], [-2., 999., -3.]])
    result = reader.read_means(means, 0, 1)
    np.testing.assert_array_equal(result.scores, [[4., 6.], [-4., 6.],
                                                [4., -6.], [-4., -6.]])
    assert result.labels.tolist() == ["NE", "NW", "SE", "SW"]
    np.testing.assert_array_equal(result.slot_scores[0], [[2., -2., 0.],
                                                         [3., -3., 0.]])
    np.testing.assert_array_equal(reader.score_slots(means), result.slot_scores)
    assert result.scores.dtype == result.slot_scores.dtype == np.float64


def test_per_row_pairs_and_reversal():
    reader = geometry()
    means = np.array([[2., 9., 3.], [2., 9., 3.], [2., 9., 3.]])
    a, b = np.array([0, 1, 2]), np.array([1, 2, 0])
    forward = reader.read_means(means, a, b)
    reverse = reader.read_means(means, b, a)
    np.testing.assert_array_equal(forward.scores, [[4., 6.], [-2., -3.], [-2., -3.]])
    np.testing.assert_array_equal(reverse.scores, -forward.scores)
    assert forward.labels.tolist() == ["NE", "SW", "SW"]
    assert reverse.labels.tolist() == ["SW", "NE", "NE"]


def test_one_dimensional_sign_and_exact_zero():
    result = geometry(1).read_means(np.array([[1., 0., 9.], [-1., 0., 9.],
                                            [0., 0., 9.]]), 0, 1)
    assert result.scores.shape == (3, 1)
    assert result.slot_scores.shape == (3, 1, 3)
    assert result.labels.tolist() == ["RIGHT", "LEFT", "RIGHT"]
    zero = geometry().read_means(np.zeros((1, 3)), 1, 0)
    np.testing.assert_array_equal(zero.scores, [[0., 0.]])
    assert zero.labels.tolist() == ["NE"]


def test_name_resolution_preserves_original_roster_addresses():
    reader = geometry()
    objects = ["Van", "Ace", "Dot"]
    a, b = reader.object_slots(objects, [("Van", "Ace"), ("Dot", "Van")])
    np.testing.assert_array_equal(a, [0, 2])
    np.testing.assert_array_equal(b, [1, 0])
    assert objects == ["Van", "Ace", "Dot"]
    for roster, pairs in [(["Van", "Van"], [("Van", "Van")]),
                          (objects, [("Van", "Missing")]),
                          (objects, [("Van", "Van")]),
                          (objects + ["Extra"], [("Van", "Ace")])]:
        with pytest.raises(ValueError):
            reader.object_slots(roster, pairs)


def test_window_mean_uses_float64_before_reduction():
    windows = np.zeros((1, 4, 3), dtype=np.float32)
    windows[0, :, 0] = [1e8, 1., -1e8, 3.]
    result = geometry(1).read_windows(windows, 0, 1)
    # float64 mean is exactly 1; a float32 reduction loses the second token.
    np.testing.assert_array_equal(result.scores, [[2.]])


def test_answer_window_excludes_answer_and_future_tokens():
    reader = geometry(1)
    hidden = np.zeros((10, 3))
    hidden[:, 0] = np.arange(1., 11.)
    first = reader.read_hidden(hidden, [4], 0, 1)
    np.testing.assert_array_equal(first.scores, [[5.]])
    changed = hidden.copy()
    changed[4:] = -1e9
    np.testing.assert_array_equal(reader.read_hidden(changed, [4], 0, 1).scores,
                                  first.scores)
    # A prefix ending immediately before the answer is sufficient.
    np.testing.assert_array_equal(reader.read_hidden(hidden[:4], [4], 0, 1).scores,
                                  first.scores)


def test_absolute_positions_with_nonzero_cache_offset():
    reader = geometry(1)
    hidden = np.zeros((12, 3))
    hidden[:, 0] = np.arange(1., 13.)
    complete = reader.read_hidden(hidden, [8, 12], [0, 1], [1, 0])
    cropped = reader.read_hidden(hidden[4:], [8, 12], [0, 1], [1, 0], hidden_offset=4)
    np.testing.assert_array_equal(complete.scores, [[13.], [-21.]])
    np.testing.assert_array_equal(cropped.scores, complete.scores)


def test_bf16_is_decoded_by_bit_pattern():
    bits = np.array([0x3F80, 0xC000, 0x3E80, 0x0000, 0x8000], dtype=np.uint16)
    decoded = decode_bf16(bits)
    np.testing.assert_array_equal(decoded, [1., -2., .25, 0., -0.])
    assert np.signbit(decoded[-1])
    reader = geometry()
    windows = np.array([[[1., 9., -2.], [2., 9., -1.],
                         [3., 9., 0.], [4., 9., 1.]]], dtype=np.float32)
    encoded = bf16_bits(windows)
    expected = reader.read_windows(windows, 0, 1)
    np.testing.assert_array_equal(reader.read_windows(encoded, 0, 1).scores,
                                  expected.scores)
    np.testing.assert_array_equal(reader.read_means(bf16_bits([[2.5, 9., -.5]]), 0, 1).scores,
                                  expected.scores)


@pytest.mark.parametrize("axes", [1, 2])
def test_empty_batches_preserve_shapes(axes):
    reader = geometry(axes)
    results = [reader.read_means(np.empty((0, 3)), 0, 1),
               reader.read_windows(np.empty((0, 4, 3)), 0, 1),
               reader.read_hidden(np.empty((0, 3)), [], 0, 1)]
    for result in results:
        assert result.scores.shape == (0, axes)
        assert result.labels.shape == (0,)
        assert result.slot_scores.shape == (0, axes, 3)


@pytest.mark.parametrize("a,b", [(0, 0), (-1, 1), (0, 3), (0., 1),
                                    ([0., 1.], [1, 0]), ([0], [1, 0]),
                                    ([[0], [1]], [1, 0]), (True, 0)])
def test_invalid_slot_addresses_are_rejected(a, b):
    with pytest.raises(INVALID):
        geometry().read_means(np.ones((2, 3)), a, b)


@pytest.mark.parametrize("hidden", [np.ones(3), np.ones((2, 4)),
                                       np.ones((2, 1, 3)),
                                       np.ones((2, 3), dtype=np.int32),
                                       np.ones((2, 3), dtype=bool),
                                       np.full((2, 3), np.nan),
                                       np.full((2, 3), np.inf),
                                       np.full((2, 3), 0x7F80, dtype=np.uint16)])
def test_invalid_mean_features_are_rejected(hidden):
    with pytest.raises(INVALID):
        geometry().read_means(hidden, 0, 1)


@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 3), (2, 5, 3), (2, 4, 2)])
def test_windows_must_have_exact_width_and_hidden_dimension(shape):
    with pytest.raises(INVALID):
        geometry().read_windows(np.ones(shape), 0, 1)


@pytest.mark.parametrize("positions,offset", [([3], 0), ([9], 0), ([-1], 0),
                                                ([4.5], 0), ([[4]], 0),
                                                ([7], 4), ([8], 4.5)])
def test_invalid_absolute_windows_are_rejected(positions, offset):
    with pytest.raises(INVALID):
        geometry().read_hidden(np.ones((8, 3)), positions, 0, 1, hidden_offset=offset)


@pytest.mark.parametrize("basis,weights", [(np.ones(3), np.ones((1, 2, 3))),
                                              (np.ones((3, 2)), np.ones((2, 3))),
                                              (np.ones((3, 2)), np.ones((1, 3, 3))),
                                              (np.ones((3, 2)), np.ones((3, 2, 3))),
                                              (np.full((3, 2), np.nan), np.ones((1, 2, 3))),
                                              (np.ones((3, 2)), np.full((1, 2, 3), np.inf))])
def test_invalid_parameters_are_rejected(basis, weights):
    with pytest.raises(INVALID):
        RelationReadout(basis, weights)


def test_parameters_are_copied_read_only_and_inputs_unchanged():
    basis = np.array([[1.], [0.]])
    weights = np.array([[[1., -1.]]])
    reader = RelationReadout(basis, weights)
    basis[:] = 0.
    weights[:] = 0.
    hidden = np.array([[[1., 7.], [2., 7.], [3., 7.], [4., 7.]]])
    before = hidden.copy()
    np.testing.assert_array_equal(reader.read_windows(hidden, 0, 1).scores, [[5.]])
    np.testing.assert_array_equal(hidden, before)
    assert not reader.basis.flags.writeable
    assert not reader.weights.flags.writeable
    with pytest.raises(ValueError):
        reader.basis[0, 0] = 99.
    with pytest.raises(ValueError):
        reader.weights[0, 0, 0] = 99.


def require_artifacts(*paths):
    if any(not path.is_file() for path in paths):
        pytest.skip("Optional archived experiment artifacts are not available")


def test_frozen_2d_scores_from_existing_test_windows():
    source = ROOT / "outputs/relation_2d_g512_h200x8_20260923"
    tuned = ROOT / "outputs/relation_2d_tuning_20260924"
    model_path = tuned / "models/gradient512__answer_pre_w4__lambda0.0001.npz"
    score_path = tuned / "scores_gradient512__answer_pre_w4__lambda0.0001.npy"
    require_artifacts(tuned / "basis.npy", model_path, score_path,
                      source / "answer_pre_rows.json", source / "answer_pre_hidden.npy")
    with np.load(model_path, allow_pickle=False) as model:
        weights = np.stack([model["Wx"], model["Wy"]])
    reader = RelationReadout(np.load(tuned / "basis.npy"), weights)
    rows = json.loads((source / "answer_pre_rows.json").read_text())
    test = [row for row in rows if row["split"] == "test"]
    sample = [test[i] for i in np.linspace(0, len(test) - 1, 16, dtype=int)]
    indices = [row["feature_row"] for row in sample]
    h = np.load(source / "answer_pre_hidden.npy", mmap_mode="r")
    saved = np.load(score_path, mmap_mode="r")[indices]
    result = reader.read_means(h[indices], [r["object_a_slot"] for r in sample],
                              [r["object_b_slot"] for r in sample])
    np.testing.assert_allclose(result.scores, saved, atol=1e-10, rtol=0)
    expected = [("N" if sy >= 0 else "S") + ("E" if sx >= 0 else "W")
                for sx, sy in saved]
    assert result.labels.tolist() == expected


def test_frozen_1d_scores_from_existing_bf16_capture():
    boundary = ROOT / "outputs/relation_boundary_w4_20260922"
    basis_path = ROOT / "outputs/relation_gradient_rank_expansion_20260919/gradient_basis.npy"
    model_path = ROOT / "outputs/gradient_position_window_20260921/models/answer_pre__gradient512__w4.npz"
    table = boundary / "answer_pre_reproduction.csv"
    require_artifacts(basis_path, model_path, table)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["available"].lower() == "true"]
    capture = int(rows[0]["capture_index"])
    sample = [r for r in rows if int(r["capture_index"]) == capture][:8]
    hidden_path = ROOT / "outputs/relation_gradient_tokens_test_20260919/token_hidden" / f"{capture:05d}.npy"
    metadata_path = boundary / "calls" / f"{capture:05d}" / "metadata.json"
    require_artifacts(hidden_path, metadata_path)
    objects = json.loads(metadata_path.read_text())["objects"]
    with np.load(model_path, allow_pickle=False) as model:
        weights = model["W"][None, :, :]
    reader = RelationReadout(np.load(basis_path, mmap_mode="r")[:, :512], weights)
    bits = np.load(hidden_path, mmap_mode="r")
    result = reader.read_hidden(bits, [int(r["source_position"]) + 1 for r in sample],
                                [objects.index(r["object_a"]) for r in sample],
                                [objects.index(r["object_b"]) for r in sample])
    np.testing.assert_allclose(result.scores[:, 0], [float(r["score"]) for r in sample],
                               atol=1e-10, rtol=0)
    assert result.labels.tolist() == [r["prediction"] for r in sample]
