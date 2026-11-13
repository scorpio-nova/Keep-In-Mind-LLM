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


def readout(model, cache, full_ids, full_positions, prefix_length, visual, blocked, max_new_tokens, tokenizer):
    language = model.model.language_model
    cache = clone_cache(cache)
    length = full_ids.shape[1]
    attention = torch.ones((1, length), dtype=torch.long, device=full_ids.device)
    if blocked:
        attention[:, :prefix_length][:, visual] = 0
    audit = AttentionAudit(language, visual) if blocked else None
    try:
        # The first answer logits are computed after the intervention, never reused
        # from the image-visible prefill.
        result = language(input_ids=full_ids[:, prefix_length:],
            position_ids=full_positions[:, :, prefix_length:], attention_mask=attention,
            past_key_values=cache, cache_position=torch.arange(prefix_length, length, device=full_ids.device),
            use_cache=True, return_dict=True)
        logits = model.lm_head(result.last_hidden_state[:, -1]).float()
        first_logits = logits.clone()
        ids = []
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        for step in range(max_new_tokens):
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite answer logits")
            token = logits.argmax(-1).reshape(1, 1).to(full_ids.device)
            ids.append(int(token.item()))
            if ids[-1] in eos or step+1 == max_new_tokens:
                break
            attention = torch.cat([attention, torch.ones_like(token)], dim=-1)
            position = full_positions[:, :, -1:] + step + 1
            result = language(input_ids=token, position_ids=position, attention_mask=attention,
                cache_position=torch.tensor([length+step], device=token.device),
                past_key_values=cache, use_cache=True, return_dict=True)
            logits = model.lm_head(result.last_hidden_state[:, -1]).float()
        return {"answer_token_ids": ids, "answer": tokenizer.decode(ids, skip_special_tokens=True),
                "generated_tokens": len(ids), "visual_attention_max": audit.maximum if audit else None,
                "audited_layer_calls": audit.calls if audit else 0,
                "first_answer_computed_after_intervention": True}, first_logits
    finally:
        if audit:
            audit.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cases", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--device-map", choices=["single", "auto"], default="single")
    ap.add_argument("--max-memory-gib", type=int, default=66)
    args = ap.parse_args()
    assert transformers.__version__ == "4.57.6", transformers.__version__
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261109)
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, args.dtype)
    placement = {}
    if args.device_map == "auto":
        placement["max_memory"] = {i: f"{args.max_memory_gib}GiB" for i in range(torch.cuda.device_count())}
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(args.model_path),
        dtype=dtype, device_map="auto" if args.device_map == "auto" else args.device,
        attn_implementation="eager", local_files_only=True, **placement).eval()
    assert model.config.model_type == "qwen3_vl", "Hybrid recurrent models need a separate adapter"
    processor = AutoProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    tokenizer = processor.tokenizer
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    cases = [c for c in manifest["cases"] if c["n_objects"] == 3][:args.cases]
    assert len(cases) == args.cases and args.cases >= 2
    snapshots = []
    for device_index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device_index)
    with torch.inference_mode():
        for case in cases:
            image = Image.open(args.data_root / case["image"]).convert("RGB")
            prefix_messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": OBSERVATION}]}]
            full_messages = prefix_messages + [{"role": "user", "content": [{"type": "text", "text": QUESTION}]}]
            prefix = processor.apply_chat_template(prefix_messages, add_generation_prompt=False, tokenize=True,
                return_dict=True, return_tensors="pt").to(args.device)
            full = processor.apply_chat_template(full_messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt").to(args.device)
            plen = prefix["input_ids"].shape[1]
            assert torch.equal(prefix["input_ids"], full["input_ids"][:, :plen])
            positions, _ = model.model.get_rope_index(full["input_ids"], full["image_grid_thw"], attention_mask=full["attention_mask"])
            prefix_positions, _ = model.model.get_rope_index(prefix["input_ids"], prefix["image_grid_thw"], attention_mask=prefix["attention_mask"])
            assert torch.equal(positions[:, :, :plen], prefix_positions)
            ids = prefix["input_ids"]
            visual = torch.zeros(plen, dtype=torch.bool, device=ids.device)
            for name in ["image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"]:
                visual |= ids[0] == getattr(model.config, name)
            assert visual.any() and (~visual).any()
            native = model.model(**full, use_cache=False, return_dict=True)
            native_last_logits = model.lm_head(native.last_hidden_state[:, -1]).float()
            del native
            observed = model.model(**prefix, use_cache=True, return_dict=True)
            cache = observed.past_key_values
            del observed
            reset_mask = torch.ones_like(ids)
            reset_mask[:, visual] = 0
            reset = model.model.language_model(input_ids=ids, attention_mask=reset_mask,
                position_ids=prefix_positions, use_cache=True, return_dict=True).past_key_values
            snapshot = {"case_id": case["case_id"], "cache": cache, "reset": reset, "visual": visual,
                        "prefix_length": plen, "full_ids": full["input_ids"], "positions": positions,
                        "native_logits": native_last_logits, "prefix_ids": ids,
                        "prefill_cache_sha256": cache_digest(cache), "image_sha256": case["image_sha256"]}
            snapshots.append(snapshot)
        all_results = []
        for index, state in enumerate(snapshots):
            donor = snapshots[(index+1) % len(snapshots)]
            assert torch.equal(state["prefix_ids"], donor["prefix_ids"]), "State swap needs identical prompt token layout"
            assert torch.equal(state["positions"], donor["positions"]), "State swap needs aligned M-RoPE positions"
            common = {"model": model, "full_ids": state["full_ids"], "full_positions": state["positions"],
                      "prefix_length": state["prefix_length"], "visual": state["visual"],
                      "max_new_tokens": args.max_new_tokens, "tokenizer": tokenizer}
            visible, visible_logits = readout(cache=state["cache"], blocked=False, **common)
            noop_max = (visible_logits-state["native_logits"]).abs().max().item()
            native_top = int(state["native_logits"].argmax(-1).item())
            assert native_top == int(visible_logits.argmax(-1).item()), "No-op split changed first greedy answer token"
            tolerance = 1e-3 if args.dtype == "float32" else .25
            torch.testing.assert_close(visible_logits, state["native_logits"], atol=tolerance, rtol=1e-4 if args.dtype == "float32" else .01)
            hidden, hidden_logits = readout(cache=state["cache"], blocked=True, **common)
            perturbed = replace_visual(state["cache"], state["visual"])
            noise_common = {**common, "max_new_tokens": 1}
            _, perturbed_logits = readout(cache=perturbed, blocked=True, **noise_common)
            torch.testing.assert_close(hidden_logits, perturbed_logits, atol=1e-5, rtol=1e-5)
            del perturbed
            reset_result, _ = readout(cache=state["reset"], blocked=True, **common)
            swapped_cache = replace_text(state["cache"], donor["cache"], state["visual"])
            swapped_result, _ = readout(cache=swapped_cache, blocked=True, **common)
            del swapped_cache
            assert cache_digest(state["cache"]) == state["prefill_cache_sha256"], "Branch modified source prefill cache"
            result = {"case_id": state["case_id"], "image_sha256": state["image_sha256"],
                "observation_prompt": OBSERVATION, "question": QUESTION,
                "prefix_token_ids": state["prefix_ids"][0].tolist(),
                "query_and_answer_header_token_ids": state["full_ids"][0, state["prefix_length"]:].tolist(),
                "generated_intermediate_description_tokens": 0,
                "visual_token_positions": state["visual"].nonzero().flatten().tolist(),
                "noop_first_logits_max_abs_error": noop_max, "noop_first_argmax_matches": True,
                "blocked_visual_KV_perturbation_max_abs_error": (hidden_logits-perturbed_logits).abs().max().item(),
                "source_cache_unchanged": True, "swap_donor_case_id": donor["case_id"],
                "V_image_visible": visible, "H_text_position_KV_only": hidden,
                "R_image_free_position_matched": reset_result, "H_swap": swapped_result,
                "scope": "Implementation smoke test on two different-object development scenes; swap is not an isolated layout counterfactual"}
            atomic_json(args.output / (state["case_id"]+".json"), result)
            all_results.append(result)
            print(json.dumps({"case_id": state["case_id"], "checks": "passed", "V": visible["answer"], "H": hidden["answer"], "reset": reset_result["answer"]}), flush=True)
        summary = {"status": "implementation_checks_passed", "cases": len(all_results),
            "model_path": str(args.model_path), "torch": torch.__version__, "transformers": transformers.__version__,
            "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
            "peak_allocated_gib_by_device": {str(i): torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())},
            "hf_device_map": {key: str(value) for key, value in model.hf_device_map.items()},
            "elapsed_seconds": time.monotonic()-started, "dtype": args.dtype, "generated_intermediate_description_tokens": 0,
            "scope": "Prefill-cache retention path; does not establish extra silent reasoning or paper-level performance"}
        atomic_json(args.output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
