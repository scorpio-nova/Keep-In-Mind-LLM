"""Small CPU contracts for the method, independent of PRISM artifacts."""
import numpy as np
import pytest

from prism_slot_probe import QueryBatch, SlotProbe, evaluate, fit_probe, gradient_basis


def batch(means, labels=None, a=None, b=None):
    n = len(means)
    return QueryBatch(means, np.zeros(n, dtype=int) if a is None else a,
                      np.ones(n, dtype=int) if b is None else b,
                      ["unit"] * n, ["trajectory"] * n, labels)


def test_known_geometry_and_pair_reversal():
    probe = SlotProbe(np.eye(2), np.array([[[1., -1.], [0., 0.]],
                                          [[0., 0.], [1., -1.]]]))
    means = np.array([[2., 3.], [-2., 3.], [2., -3.], [-2., -3.], [0., 0.]])
    result = probe.predict(batch(means))
    np.testing.assert_array_equal(result.scores, 2 * means)
    assert result.labels.tolist() == ["NE", "NW", "SE", "SW", "NE"]
    reverse = probe.predict(batch(means, a=np.ones(5, dtype=int), b=np.zeros(5, dtype=int)))
    np.testing.assert_array_equal(reverse.scores, -result.scores)


@pytest.mark.parametrize("dimension", [1, 2])
def test_fit_predict_save_load(dimension, tmp_path):
    means = np.tile(np.array([[2., 3.], [-2., 3.], [2., -3.], [-2., -3.]]), (8, 1))
    labels = (["RIGHT", "LEFT", "RIGHT", "LEFT"] if dimension == 1 else
              ["NE", "NW", "SE", "SW"]) * 8
    data = batch(means, labels)
    probe = fit_probe(data, np.eye(2), n_slots=2, dimension=dimension)
    np.testing.assert_allclose(probe.weights.sum(axis=-1), 0., atol=1e-14)
    assert evaluate(data, probe.predict(data))["micro"] == 1.0
    path = tmp_path / "model.npz"
    probe.save(path)
    restored = SlotProbe.load(path)
    np.testing.assert_array_equal(restored.predict(data).scores, probe.predict(data).scores)
    assert restored.window_size == 4 and restored.layer == 35
    with pytest.raises(FileExistsError):
        probe.save(path)


def test_unit_weighted_basis_and_two_axis_trace_balance():
    # Unequal row counts: each unit must still have half the total mass.
    gradients = np.array([[2., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
    basis = gradient_basis(gradients, ["a", "b", "b", "b", "b"], rank=1)
    np.testing.assert_allclose(basis @ basis.T, [[1., 0.], [0., 0.]], atol=1e-14)
    gx = np.array([[10., 0.], [0., 1.]])
    gy = np.array([[1., 1.], [0., 2.]])
    first = gradient_basis(np.stack([gx, gy]), ["a", "a"], rank=1)
    scaled = gradient_basis(np.stack([gx * 100, gy]), ["a", "a"], rank=1)
    np.testing.assert_allclose(first @ first.T, scaled @ scaled.T, atol=1e-13)
    cov = (gx.T @ gx / np.sum(gx * gx) + gy.T @ gy / np.sum(gy * gy)) / 2
    _, vectors = np.linalg.eigh(cov)
    expected = vectors[:, -1:]
    np.testing.assert_allclose(first @ first.T, expected @ expected.T, atol=1e-13)


def test_method_rejects_bad_inputs():
    with pytest.raises(ValueError):
        fit_probe(batch(np.ones((2, 2))), np.eye(2), n_slots=2)
    with pytest.raises(ValueError):
        fit_probe(batch(np.ones((2, 2)), ["NE", "SW"]), np.eye(2), n_slots=2, dimension=1)
    with pytest.raises(ValueError):
        fit_probe(batch(np.ones((2, 2)), ["LEFT", "RIGHT"]), np.eye(2), regularization=0)
    with pytest.raises(ValueError):
        SlotProbe(np.eye(2), np.ones((1, 3, 2)))
    with pytest.raises(ValueError):
        gradient_basis(np.full((2, 2), np.nan), ["a", "a"], rank=1)
    with pytest.raises(ValueError, match="strings"):
        gradient_basis(np.eye(2), ["1", 1], rank=1)
