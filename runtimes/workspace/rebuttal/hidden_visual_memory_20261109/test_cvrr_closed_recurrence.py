"""Single-device audit of closed-visual recurrence in the pinned CVRR release.

R1 is the released image-conditioned anchor. Only subsequent recurrent calls
lose visual keys. This is a new inference ablation, not the released method.
No weights, prompts, positions, or learned transitions are changed.
The scoped module patch is intentionally single-threaded.
"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import importlib
import json
from pathlib import Path
import sys
import time
import types

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText

from test_qwen_state_retention import QUESTION, atomic_json, tensors


@contextmanager
def intercept_recurrence(runtime, closed=False, noise=False):
    source = sys.modules[type(runtime).__module__]
    helper = importlib.import_module(source.__package__ + ".source_splitting")
    original_method = runtime._encode_visual_full_state_recurrence
    original_range = source.run_layer_range
    cell_index = int(runtime.config.ell_star) + 1
    audit = {"closed": closed, "noise_visual_rows_after_R1": noise,
             "recurrent_calls": 0, "blocked_calls": 0, "attention_calls": 0,
             "maximum_blocked_attention": 0.0, "states": []}

    def method(_self, q_text, q_pad, text_ctx, visual_bundle):
        _, _, text_rows = visual_bundle
        visual_rows = ~text_rows
        assert visual_rows.any() and text_rows.any()
        audit["visual_positions"] = visual_rows[0].nonzero().flatten().tolist()
        audit["text_positions"] = text_rows[0].nonzero().flatten().tolist()

        def layer_range(tm, ctx, start, stop=None, **kwargs):
            is_cell = start == cell_index and stop == cell_index + 1 and not kwargs.get("use_cache", False)
            if not is_cell:
                return original_range(tm, ctx, start, stop, **kwargs)
            audit["recurrent_calls"] += 1
            # The first multimodal call constructs the native R1 anchor.
            block = closed and audit["recurrent_calls"] > 1
            handle = None
            if block:
                assert ctx.past_key_values is None
                # Original M-RoPE and causal/padding constraints are preserved.
                ctx = helper.block_attention_edges(
                    replace(ctx, deepstack_visual_embeds=None, visual_pos_masks=None),
                    torch.ones_like(text_rows), visual_rows)
                if noise:
                    hidden = kwargs["hidden_states"].clone()
                    hidden[visual_rows] = torch.randn_like(hidden[visual_rows]) * .1
                    kwargs["hidden_states"] = hidden

                def hook(_module, _args, output):
                    weights = output[1]
                    assert weights is not None, "Eager attention required for audit"
                    maximum = weights[..., visual_rows[0]].abs().amax().item()
                    audit["maximum_blocked_attention"] = max(audit["maximum_blocked_attention"], maximum)
                    audit["attention_calls"] += 1
                    assert maximum <= 1e-7, maximum

                handle = tm.layers[cell_index].self_attn.register_forward_hook(hook)
                audit["blocked_calls"] += 1
            try:
                output = original_range(tm, ctx, start, stop, **kwargs)
                audit["states"].append(output[text_rows].detach().cpu())
                return output
            finally:
                if handle is not None:
                    handle.remove()

        source.run_layer_range = layer_range
        try:
            return original_method(q_text, q_pad, text_ctx, visual_bundle)
        finally:
            source.run_layer_range = original_range

    runtime._encode_visual_full_state_recurrence = types.MethodType(method, runtime)
    try:
        yield audit
    finally:
        runtime._encode_visual_full_state_recurrence = original_method
        source.run_layer_range = original_range


def last_logits(runtime, upper, mask):
    last = mask.long().sum(-1) - 1
    hidden = upper[torch.arange(upper.shape[0], device=upper.device), last]
    return runtime.backbone.lm_head(runtime.text_model.norm(hidden)).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(str(args.model_path),
        trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    runtime = model.runtime
    assert runtime.config.visual_counterfactual_recurrence
    assert int(runtime.config.num_workspace_steps) == 4
    # Same explicit backend for the untouched baseline and all intervention arms.
    runtime.text_model.config._attn_implementation = "eager"
    for layer in runtime.text_model.layers:
        layer.self_attn.config._attn_implementation = "eager"
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    case = next(c for c in manifest["cases"] if c["n_objects"] == 3)
    image = Image.open(args.data_root / case["image"]).convert("RGB")
    inputs = model.prepare_inputs(image, QUESTION)
    for name in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
        assert not inputs["question_ids"].eq(getattr(runtime.config, name)).any()
    torch.cuda.reset_peak_memory_stats()

    def run(label, closed=None, noise=False, decode=True):
        runtime.config.er_step_override = 0
        with torch.inference_mode():
            if closed is None:
                upper, cache, _, _ = runtime.prefill(**inputs)
                audit = None
            else:
                with intercept_recurrence(runtime, closed, noise) as audit:
                    upper, cache, _, _ = runtime.prefill(**inputs)
                assert audit["recurrent_calls"] == 4
                assert audit["blocked_calls"] == (3 if closed else 0)
                assert audit["attention_calls"] == audit["blocked_calls"]
            logits = last_logits(runtime, upper, inputs["question_attention_mask"])
            lengths = {key.shape[-2] for key, _ in tensors(cache)}
            assert lengths == {inputs["question_ids"].shape[1]}, lengths
            tokens = None
            if decode:
                tokens = runtime._greedy_decode_from_prefill(upper, cache,
                    inputs["question_ids"], inputs["question_attention_mask"],
                    max_new_tokens=args.max_new_tokens, eos_token_id=model.tokenizer.eos_token_id)
            result = {"label": label, "answer": model.tokenizer.decode(tokens[0], skip_special_tokens=True) if tokens is not None else None,
                "answer_token_ids": tokens[0].tolist() if tokens is not None else None,
                "answer_cache_sequence_lengths": sorted(lengths),
                "question_token_count": inputs["question_ids"].shape[1],
                "first_answer_logits_computed_after_recurrence": True,
                "generated_intermediate_description_tokens": 0}
            if audit is not None:
                result["audit"] = {k: v for k, v in audit.items() if k != "states"}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return result, logits.detach().cpu(), audit

    native, logits_native, _ = run("released_open_visual_T4")
    noop, logits_noop, audit_noop = run("interceptor_noop_T4", closed=False, decode=False)
    torch.testing.assert_close(logits_native, logits_noop, atol=0, rtol=0)
    closed, logits_closed, audit_closed = run("closed_visual_after_R1_T4", closed=True)
    noise, logits_noise, audit_noise = run("closed_visual_with_visual_noise_T4", closed=True, noise=True, decode=False)
    torch.testing.assert_close(audit_noop["states"][0], audit_closed["states"][0], atol=0, rtol=0)
    torch.testing.assert_close(logits_closed, logits_noise, atol=1e-5, rtol=1e-5)
    for a, b in zip(audit_closed["states"], audit_noise["states"]):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    result = {"status": "closed_visual_recurrence_contract_passed", "case_id": case["case_id"],
        "image_sha256": case["image_sha256"], "question": QUESTION,
        "native_noop_max_abs_logits": (logits_native-logits_noop).abs().max().item(),
        "closed_visual_noise_max_abs_logits": (logits_closed-logits_noise).abs().max().item(),
        "R1_identical": True, "backend": "eager for all arms", "native_T": 4,
        "native": native, "noop": noop, "closed": closed, "noise": noise,
        "elapsed_seconds": time.monotonic()-start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
        "scope": "Single development case, inference intervention on a trained latent model. Does not demonstrate improved reasoning or base-model innate ability."}
    atomic_json(args.output / "closed_recurrence_smoke.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in ["native", "noop", "closed", "noise"]}), flush=True)


if __name__ == "__main__":
    main()
