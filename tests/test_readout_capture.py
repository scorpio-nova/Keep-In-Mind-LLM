"""CPU contracts for extracting frozen causal block-output windows."""
from __future__ import annotations

import numpy as np
import pytest
import pytest
pytest.importorskip("torch", reason="Optional Torch runtime is not installed")
import torch

from prism_readout.capture import capture_windows, read_from_model
from prism_readout.reader import RelationReadout, decode_bf16


class CausalBlock(torch.nn.Module):
    def __init__(self, index, events, *, tuple_output=False, fail_at=None):
        super().__init__()
        self.index = index
        self.events = events
        self.tuple_output = tuple_output
        self.fail_at = fail_at
        self.gain = torch.nn.Parameter(torch.tensor([0.125, 0.25, 0.375]))
        self.tail = (object(), {"block": index})
        self.last_output = None

    def forward(self, value):
        self.events.append((self.index, torch.is_grad_enabled(), value.requires_grad))
        if self.index == self.fail_at:
            raise RuntimeError("intentional block failure")
        # A causal computation: a later token cannot affect an earlier state.
        value = value + value.cumsum(dim=1) * self.gain
        self.last_output = value.detach().clone()
        return (value, *self.tail) if self.tuple_output else value


class TinyBackbone(torch.nn.Module):
    def __init__(self, *, tuple_output=False, fail_at=None):
        super().__init__()
        self.events = []
        self.tail_checks = []
        self.layers = torch.nn.ModuleList([
            CausalBlock(i, self.events, tuple_output=tuple_output, fail_at=fail_at)
            for i in range(5)
        ])
        self.last_input = None

    def forward(self, input_ids):
        self.last_input = input_ids.detach().clone()
        ids = input_ids.to(self.layers[0].gain.dtype)
        value = torch.stack((ids, -ids / 2, ids / 4), dim=-1)
        for block in self.layers:
            output = block(value)
            if isinstance(output, tuple):
                # Prefix hooks must preserve every non-hidden output verbatim.
                assert output[1] is block.tail[0]
                assert output[2] is block.tail[1]
                self.tail_checks.append(block.index)
                value = output[0]
            else:
                value = output
        return value


class TinyAdapter:
    input_device = "cpu"

    def __init__(self, *, dtype=torch.bfloat16, tuple_output=False, fail_at=None):
        self.model = TinyBackbone(tuple_output=tuple_output, fail_at=fail_at).to(dtype)
        self.model.requires_grad_(False)
        self.model.eval()
        self.layers = self.model.layers

    def forward(self, input_ids):
        return self.model(input_ids)


def full_reference(adapter, ids, layer):
    with torch.no_grad():
        adapter.forward(torch.tensor([ids], dtype=torch.long))
    hidden = adapter.layers[layer].last_output[0].clone()
    adapter.model.events.clear()
    adapter.model.tail_checks.clear()
    return hidden


def parameter_snapshot(adapter):
    return [(p, p.detach().clone(), p.requires_grad, p.grad)
            for p in adapter.model.parameters()]


def assert_parameters_unchanged(snapshot):
    for parameter, value, requires_grad, grad in snapshot:
        torch.testing.assert_close(parameter, value, rtol=0, atol=0)
        assert parameter.requires_grad is requires_grad
        assert parameter.grad is grad


@pytest.mark.parametrize("tuple_output", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layer", [0, 2])
def test_matches_full_causal_forward_and_stops_at_target(tuple_output, dtype, layer):
    adapter = TinyAdapter(dtype=dtype, tuple_output=tuple_output)
    ids = [2, 7, 1, 5, 3, 8, 4, 9, 6]
    positions = [6, 3, 4, 6, 9]  # Unsorted, repeated, overlapping, and prefix end.
    hidden = full_reference(adapter, ids, layer)
    snapshot = parameter_snapshot(adapter)

    actual = capture_windows(adapter, ids, positions, layer=layer, window_size=3)
    expected = torch.stack([hidden[p - 3:p] for p in positions]).contiguous()
    assert actual.shape == (5, 3, 3)
    if dtype == torch.bfloat16:
        assert actual.dtype == np.uint16
        np.testing.assert_array_equal(actual, expected.view(torch.uint16).numpy())
        np.testing.assert_array_equal(decode_bf16(actual), expected.float().numpy())
    else:
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected.numpy())

    assert [event[0] for event in adapter.model.events] == list(range(layer + 1))
    assert all(event[1] for event in adapter.model.events)
    assert all(event[2] for event in adapter.model.events[1:])
    assert adapter.model.last_input.tolist() == [ids]  # No sequence truncation.
    assert adapter.model.tail_checks == (list(range(layer)) if tuple_output else [])
    assert all(not block._forward_hooks for block in adapter.layers)
    assert not adapter.model.training
    assert_parameters_unchanged(snapshot)


def test_own_answer_and_future_tokens_cannot_change_preanswer_window():
    adapter = TinyAdapter(tuple_output=True)
    ids = [2, 7, 1, 5, 3, 8, 4, 9]
    original = capture_windows(adapter, ids, [5], layer=2, window_size=3)
    changed = capture_windows(adapter, ids[:5] + [91, 82, 73], [5],
                              layer=2, window_size=3)
    np.testing.assert_array_equal(changed, original)


def test_outer_no_grad_is_temporarily_overridden_and_restored():
    adapter = TinyAdapter()
    with torch.no_grad():
        result = capture_windows(adapter, [1, 2, 3, 4], [4], layer=2, window_size=2)
        assert not torch.is_grad_enabled()
    assert result.shape == (1, 2, 3)
    assert all(grad_enabled for _, grad_enabled, _ in adapter.model.events)
    assert all(p.grad is None and not p.requires_grad for p in adapter.model.parameters())


def test_inference_mode_is_rejected_before_forward_or_hook_registration():
    adapter = TinyAdapter()
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        capture_windows(adapter, [1, 2, 3], [3], layer=1, window_size=2)
    assert adapter.model.events == []
    assert all(not block._forward_hooks for block in adapter.layers)


def test_failure_propagates_and_removes_only_its_own_hooks():
    adapter = TinyAdapter(tuple_output=True, fail_at=1)
    observed = []
    handles = [block.register_forward_hook(
        lambda module, inputs, output: observed.append(module.index)
    ) for block in adapter.layers]
    existing = [dict(block._forward_hooks) for block in adapter.layers]
    snapshot = parameter_snapshot(adapter)
    try:
        with pytest.raises(RuntimeError, match="intentional block failure"):
            capture_windows(adapter, [1, 2, 3, 4], [4], layer=2, window_size=2)
        assert observed == [0]
        assert [dict(block._forward_hooks) for block in adapter.layers] == existing
        assert_parameters_unchanged(snapshot)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("invalid_state", ["training", "requires_grad", "existing_grad"])
def test_requires_a_frozen_eval_backbone_without_mutating_it(invalid_state):
    adapter = TinyAdapter()
    parameter = next(adapter.model.parameters())
    if invalid_state == "training":
        adapter.model.train()
    elif invalid_state == "requires_grad":
        parameter.requires_grad_(True)
    else:
        parameter.grad = torch.ones_like(parameter)
    snapshot = parameter_snapshot(adapter)
    was_training = adapter.model.training
    with pytest.raises(ValueError, match="eval mode|frozen"):
        capture_windows(adapter, [1, 2, 3], [3], layer=1, window_size=2)
    assert adapter.model.training is was_training
    assert adapter.model.events == []
    assert all(not block._forward_hooks for block in adapter.layers)
    assert_parameters_unchanged(snapshot)


@pytest.mark.parametrize("kwargs", [
    {"answer_positions": [1]},
    {"answer_positions": [5]},
    {"answer_positions": [3.0]},
    {"answer_positions": []},
    {"layer": 5},
    {"window_size": 0},
])
def test_invalid_capture_request_fails_before_forward(kwargs):
    adapter = TinyAdapter()
    request = dict(answer_positions=[3], layer=1, window_size=2)
    request.update(kwargs)
    with pytest.raises(ValueError):
        capture_windows(adapter, [1, 2, 3, 4], **request)
    assert adapter.model.events == []
    assert all(not block._forward_hooks for block in adapter.layers)


@pytest.mark.parametrize("dimension", [1, 2])
def test_read_from_model_uses_reader_layer_window_and_query_order(dimension):
    adapter = TinyAdapter(tuple_output=True)
    basis = np.eye(3, dtype=np.float64)
    heads = np.array([[[1., -1.], [0., 0.], [0., 0.]],
                      [[0., 0.], [1., -1.], [0., 0.]]])[:dimension]
    reader = RelationReadout(basis, heads, layer=1, window_size=2)
    ids, positions = [2, 7, 1, 5, 3, 8, 4], [3, 7, 3]
    a, b = np.array([0, 1, 0]), np.array([1, 0, 1])
    hidden = full_reference(adapter, ids, reader.layer).float().numpy().astype(np.float64)
    means = np.stack([hidden[p - 2:p].mean(axis=0) for p in positions])
    expected_slots = np.stack([(means @ basis) @ head for head in heads], axis=1)
    expected_scores = expected_slots[np.arange(3), :, a] - expected_slots[np.arange(3), :, b]

    result = read_from_model(reader, adapter, ids, positions, a, b)

    np.testing.assert_allclose(result.slot_scores, expected_slots, rtol=0, atol=0)
    np.testing.assert_allclose(result.scores, expected_scores, rtol=0, atol=0)
    assert result.labels.tolist() == (["RIGHT", "LEFT", "RIGHT"] if dimension == 1
                                      else ["SE", "NW", "SE"])
    assert [event[0] for event in adapter.model.events] == [0, 1]
