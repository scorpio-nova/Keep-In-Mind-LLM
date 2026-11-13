"""Qwen3-VL prefill-cache intervention smoke test; no generated scene note.

Pinned to Transformers 4.57.6. This checks implementation, not a paper result.
Readout calls the text decoder directly, so neither pixels nor DeepStack features
can be injected after the branch point. Original M-RoPE positions are preserved.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch
from PIL import Image
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

OBSERVATION = (
    "Observe the objects and their spatial arrangement. Retain the scene internally "
    "for a later question. Do not write a scene description, scratchpad, or answer now."
)
QUESTION = (
    "List all visible geometric objects ordered from left to right in the image. "
    "Return only a JSON array; each entry has color and shape. Do not include reasoning."
)


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def tensors(cache):
    if not hasattr(cache, "layers"):
        raise TypeError("Expected Transformers DynamicCache with .layers")
    for layer in cache.layers:
        if not hasattr(layer, "keys") or not hasattr(layer, "values"):
            raise TypeError("Unsupported cache layer layout")
        yield layer.keys, layer.values


def cache_digest(cache):
    digest = hashlib.sha256()
    for key, value in tensors(cache):
        for tensor in (key, value):
            raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            digest.update(raw)
    return digest.hexdigest()


def clone_cache(cache):
    result = copy.deepcopy(cache)
    for (key, value), (other_key, other_value) in zip(tensors(cache), tensors(result)):
        assert key.data_ptr() != other_key.data_ptr() and value.data_ptr() != other_value.data_ptr()
    return result


def replace_visual(cache, positions):
    result = clone_cache(cache)
    for key, value in tensors(result):
        # Finite, moderately scaled values: masked source tokens must be irrelevant.
        for tensor in (key, value):
            local_positions = positions.to(tensor.device)
            selected = tensor[:, :, local_positions, :]
            tensor[:, :, local_positions, :] = torch.randn_like(selected) * .1
    return result


def replace_text(cache, donor, visual):
    result = clone_cache(cache)
    for (key, value), (donor_key, donor_value) in zip(tensors(result), tensors(donor)):
        assert key.shape == donor_key.shape
        local_text = (~visual).to(key.device)
        key[:, :, local_text, :] = donor_key[:, :, local_text, :]
        value[:, :, local_text, :] = donor_value[:, :, local_text, :]
    return result


class AttentionAudit:
    def __init__(self, language_model, visual):
        self.maximum = 0.0
        self.calls = 0
        self.visual = visual
        self.layers = len(language_model.layers)
        self.handles = [layer.self_attn.register_forward_hook(self.hook) for layer in language_model.layers]

    def hook(self, _module, _inputs, output):
        weights = output[1]
        if weights is None:
            raise RuntimeError("Attention probabilities unavailable; load with eager attention")
        indices = self.visual.nonzero().flatten().to(weights.device)
        value = weights.index_select(-1, indices).abs().amax().item()
        self.maximum = max(self.maximum, value)
        self.calls += 1
        if value > 1e-7:
            raise RuntimeError(f"Blocked visual attention is nonzero: {value}")

    def close(self):
        for handle in self.handles:
            handle.remove()


def readout(model, cache, full_ids, full_positions, prefix_length, visual, blocked, tokenizer,
            first_logits_only=False, on_progress=None, replay_token_ids=None):
    language = model.model.language_model
    cache = clone_cache(cache)
    length = full_ids.shape[1]
    attention = torch.ones((1, length), dtype=torch.long, device=full_ids.device)
    if blocked:
        attention[:, :prefix_length][:, visual] = 0
    audit = AttentionAudit(language, visual) if blocked else None
    ids = []
    step = 0
    last_checkpoint = time.monotonic()
    def checkpoint(status, error=None):
        if on_progress is not None:
            on_progress(dict(status=status,answer_token_ids=ids.copy(),
                generated_tokens=len(ids),answer=tokenizer.decode(ids,skip_special_tokens=True),
                continuation_replay_tokens=len(replay_token_ids or []),error=error,
                attention_prefix_length=full_ids.shape[1],at=time.time(),
                no_experimental_generation_limit=True,checkpoint_is_not_final_answer=True))
    try:
        # The first answer logits are computed after the intervention, never reused
        # from the image-visible prefill.
        result = language(input_ids=full_ids[:, prefix_length:],
            position_ids=full_positions[:, :, prefix_length:], attention_mask=attention,
            past_key_values=cache, cache_position=torch.arange(prefix_length, length, device=full_ids.device),
            use_cache=True, return_dict=True)
        logits = model.lm_head(result.last_hidden_state[:, -1]).float()
        first_logits = logits.clone()
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        native_context = model.config.text_config.max_position_embeddings
        stop = 'native_context_exhausted'
        while length + step < native_context:
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite answer logits")
            if replay_token_ids and len(ids)<len(replay_token_ids):
                token=torch.tensor([[replay_token_ids[len(ids)]]],device=full_ids.device)
            else:
                token = logits.argmax(-1).reshape(1, 1).to(full_ids.device)
            ids.append(int(token.item()))
            if ids[-1] in eos:
                stop = 'eos'
                break
            if first_logits_only:
                stop = 'logit_audit'
                break
            if on_progress is not None and time.monotonic()-last_checkpoint>=20:
                checkpoint('generating')
                last_checkpoint=time.monotonic()
            attention = torch.cat([attention, torch.ones_like(token)], dim=-1)
            position = full_positions[:, :, -1:] + step + 1
            result = language(input_ids=token, position_ids=position, attention_mask=attention,
                cache_position=torch.tensor([length+step], device=token.device),
                past_key_values=cache, use_cache=True, return_dict=True)
            logits = model.lm_head(result.last_hidden_state[:, -1]).float()
            step += 1
        if not first_logits_only:checkpoint('generation_finished')
        return {"answer_token_ids": ids, "answer": tokenizer.decode(ids, skip_special_tokens=True),
                "generated_tokens": len(ids), "stop_reason": stop, "hit_token_budget": False, "visual_attention_max": audit.maximum if audit else None,
                "audited_layer_calls": audit.calls if audit else 0,
                "first_answer_computed_after_intervention": True}, first_logits
    except Exception as error:
        checkpoint('resource_failure' if isinstance(error,torch.OutOfMemoryError) else 'execution_error',
                   type(error).__name__+': '+str(error))
        raise
    finally:
        if audit:
            audit.close()

