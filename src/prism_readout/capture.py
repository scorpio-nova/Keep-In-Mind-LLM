# SPDX-License-Identifier: MIT
"""Optional Torch capture matching the frozen PRISM prefix-forward path."""
from __future__ import annotations

import numpy as np

from .reader import RelationReadout, ReadoutResult, _indices, _integer


def capture_windows(model, input_ids, answer_positions, *, layer=35, window_size=4):
    """Capture block-output windows from a frozen LensModel-style adapter.

    The adapter exposes ``layers``, ``model``, ``input_device`` and ``forward``.
    Its model must already be frozen and in eval mode. As in the historical
    Qwen captures, prefix blocks detach their outputs and enable activation
    gradients, then a private exception stops execution at the target block.
    This function does not call backward, alter parameter flags, truncate the
    provided input, or use a KV cache. It returns uint16 BF16 bits when the
    block output is BF16, otherwise floating-point NumPy windows.
    """
    import torch

    layer = _integer(layer, "layer", 0)
    width = _integer(window_size, "window_size", 1)
    ids = _indices(input_ids, "input_ids")
    positions = _indices(answer_positions, "answer_positions")
    if not len(ids) or not len(positions):
        raise ValueError("Capture requires input tokens and at least one answer position")
    if np.any(positions < width) or np.any(positions > len(ids)):
        raise ValueError("Answer position has a short window or is outside input_ids")
    if layer >= len(model.layers):
        raise ValueError("Requested layer is outside the decoder stack")
    if torch.is_inference_mode_enabled():
        raise ValueError("Capture requires the historical grad-enabled path, not inference_mode")
    if model.model.training:
        raise ValueError("Backbone must be in eval mode before capture")
    if any(p.requires_grad or p.grad is not None for p in model.model.parameters()):
        raise ValueError("Backbone parameters must be frozen with no existing gradients")

    window_indices = positions[:, None] + np.arange(-width, 0)
    unique, inverse = np.unique(window_indices, return_inverse=True)
    handles, saved = [], {}

    class Captured(Exception):
        pass

    def take(index):
        def hook(module, inputs, output):
            value = output if torch.is_tensor(output) else output[0]
            if index == layer:
                if value.ndim != 3 or value.shape[:2] != (1, len(ids)):
                    raise ValueError("Expected a single full-sequence block output [1,T,H]")
                selected = value[0, unique.tolist()].detach().contiguous()
                if selected.dtype == torch.bfloat16:
                    saved["hidden"] = selected.view(torch.uint16).cpu().numpy().copy()
                else:
                    saved["hidden"] = selected.cpu().numpy().copy()
                raise Captured()
            value = value.detach().requires_grad_(True)
            return value if torch.is_tensor(output) else (value, *output[1:])
        return hook

    try:
        for index in range(layer + 1):
            handles.append(model.layers[index].register_forward_hook(take(index)))
        try:
            with torch.enable_grad():
                model.forward(torch.tensor(ids[None, :], device=model.input_device, dtype=torch.long))
        except Captured:
            pass
        if "hidden" not in saved:
            raise RuntimeError("Model forward did not visit the requested decoder block")
        return saved["hidden"][inverse.reshape(window_indices.shape)]
    finally:
        for handle in handles:
            handle.remove()


def read_from_model(reader: RelationReadout, model, input_ids, answer_positions,
                    a_slots, b_slots) -> ReadoutResult:
    """Extract windows using reader metadata, then apply the frozen slot head."""
    windows = capture_windows(model, input_ids, answer_positions,
                              layer=reader.layer, window_size=reader.window_size)
    return reader.read_windows(windows, a_slots, b_slots)
