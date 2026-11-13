"""Run actual Qwen3-VL code with tiny random weights, independent of downloads.

Only validates masking/cache mechanics. It has no learned visual capability.
"""
import json
import argparse
from pathlib import Path

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from test_qwen_state_retention import readout, cache_digest, replace_visual


class Tokenizer:
    def decode(self, ids, **kwargs):
        return str(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-two-gpus", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(1)
    config = Qwen3VLConfig(
        image_token_id=3, video_token_id=11, vision_start_token_id=4, vision_end_token_id=5,
        text_config={"vocab_size": 100, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
            "out_hidden_size": 64, "patch_size": 2, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1]},
    )
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    model = Qwen3VLForConditionalGeneration(config).eval()
    device = "cpu"
    if args.shard_two_gpus:
        from accelerate import dispatch_model
        assert torch.cuda.device_count() == 2
        model = dispatch_model(model, device_map={
            "model.visual": 0, "model.language_model.embed_tokens": 0,
            "model.language_model.layers.0": 0, "model.language_model.layers.1": 1,
            "model.language_model.layers.2": 1, "model.language_model.norm": 1,
            "model.language_model.rotary_emb": 0, "lm_head": 1}, skip_keys="past_key_values")
        device = "cuda:0"
    prefix = torch.tensor([[1, 4, 3, 5, 6, 7]], device=device)
    full = torch.tensor([[1, 4, 3, 5, 6, 7, 8, 9, 10]], device=device)
    pixels = torch.randn(4, 24, device=device)
    grid = torch.tensor([[1, 2, 2]], device=device)
    visual = torch.tensor([False, True, True, True, False, False], device=device)
    with torch.inference_mode():
        positions, _ = model.model.get_rope_index(full, grid, attention_mask=torch.ones_like(full))
        pref_pos = positions[:, :, :prefix.shape[1]]
        original = model.model(input_ids=full, pixel_values=pixels, image_grid_thw=grid, use_cache=False)
        native_logits = model.lm_head(original.last_hidden_state[:, -1]).float()
        cache = model.model(input_ids=prefix, pixel_values=pixels, image_grid_thw=grid, use_cache=True).past_key_values
        before = cache_digest(cache)
        common = dict(model=model, full_ids=full, full_positions=positions, prefix_length=6,
                      visual=visual, max_new_tokens=3, tokenizer=Tokenizer())
        visible, logits_v = readout(cache=cache, blocked=False, **common)
        torch.testing.assert_close(logits_v, native_logits, atol=1e-5, rtol=1e-5)
        hidden, logits_h = readout(cache=cache, blocked=True, **common)
        perturbed = replace_visual(cache, visual)
        _, logits_p = readout(cache=perturbed, blocked=True, **common)
        torch.testing.assert_close(logits_h, logits_p, atol=1e-6, rtol=1e-6)
        mask = torch.ones_like(prefix)
        mask[:, visual] = 0
        reset = model.model.language_model(input_ids=prefix, attention_mask=mask,
            position_ids=pref_pos, use_cache=True).past_key_values
        reset_answer, _ = readout(cache=reset, blocked=True, **common)
        assert cache_digest(cache) == before
    result = {"status": "tiny_two_gpu_contract_passed" if args.shard_two_gpus else "tiny_architecture_contract_passed", "trained_weights": False,
        "noop_max_abs_logits": (logits_v-native_logits).abs().max().item(),
        "masked_KV_perturbation_max_abs_logits": (logits_h-logits_p).abs().max().item(),
        "blocked_attention_max": hidden["visual_attention_max"],
        "attention_layer_calls": hidden["audited_layer_calls"],
        "source_cache_unchanged": True, "reset_no_visual_features": True,
        "scope": "Actual Transformers Qwen3-VL tiny random model, not visual capability results"}
    name = "tiny_two_gpu_contract.json" if args.shard_two_gpus else "tiny_cache_contract.json"
    path = Path(__file__).resolve().parent.parent / "results" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
