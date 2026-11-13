"""Exercise actual Qwen3-VL with tiny random weights, not learned vision.

The mock processor only supplies token/pixel fixtures. The preparation loop,
all six model forwards, KV masks, positions, and cache audit use real code.
"""
import json
import argparse
from pathlib import Path

import torch
from transformers import BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from run_ready import evaluate_state, import_helper, prepare, ready_at_end, save, surface_flags


class FixtureTokenizer:
    unk_token_id = 0
    force_ready = False

    def convert_tokens_to_ids(self, text):
        assert text == '<|im_end|>'
        return 2

    def decode(self, ids, **kwargs):
        if self.force_ready:
            return 'neutral fixture\nREADY'
        return ' '.join('fixture' + str(i) for i in ids)

    def encode(self, text, **kwargs):
        assert '<|im_start|>user' in text
        return [12, 13, 14]


class FixtureProcessor:
    tokenizer = FixtureTokenizer()

    def __init__(self, pixels):
        self.pixels = pixels

    def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
        ids = [1, 4, 3, 5, 6, 7] + ([8, 9] if add_generation_prompt else [])
        return BatchFeature({'input_ids': torch.tensor([ids]),
            'attention_mask': torch.ones(1, len(ids), dtype=torch.long),
            'pixel_values': self.pixels.clone(), 'image_grid_thw': torch.tensor([[1, 2, 2]])})


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--helper', type=Path, default=root.parent / 'hidden_visual_memory_20261109/test_qwen_state_retention.py')
    args = ap.parse_args()
    assert ready_at_end('neutral\nREADY')
    assert ready_at_end('READY\n')
    assert ready_at_end('preparation complete. READY')
    assert not ready_at_end('ALREADY')
    assert not ready_at_end('READY\nmore text')
    assert surface_flags('blue cube on the left')['scene_vocabulary_matches'] == {'blue': 1, 'cube': 1, 'left': 1}
    torch.manual_seed(20261110)
    config = Qwen3VLConfig(image_token_id=3, video_token_id=11,
        vision_start_token_id=4, vision_end_token_id=5,
        text_config={'vocab_size': 100, 'hidden_size': 64, 'intermediate_size': 128,
            'num_hidden_layers': 3, 'num_attention_heads': 4, 'num_key_value_heads': 2,
            'head_dim': 16, 'rope_scaling': {'rope_type': 'default',
                'mrope_section': [2, 3, 3], 'mrope_interleaved': True}},
        vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64,
            'num_heads': 4, 'out_hidden_size': 64, 'patch_size': 2,
            'spatial_merge_size': 2, 'temporal_patch_size': 2,
            'num_position_embeddings': 64, 'deepstack_visual_indexes': [0, 1]})
    config._attn_implementation = 'eager'
    config.text_config._attn_implementation = 'eager'
    config.vision_config._attn_implementation = 'eager'
    model = Qwen3VLForConditionalGeneration(config).eval()
    model.generation_config.eos_token_id = 2
    processor = FixtureProcessor(torch.randn(4, 24))
    protocol = json.loads((root / 'protocol.json').read_text())
    protocol['preparation_max_new_tokens'] = 3
    protocol['answer_max_new_tokens'] = 3
    helper = import_helper(args.helper)
    with torch.inference_mode():
        state = prepare(model, processor, None, protocol, 'cpu')
        record = state['record']
        assert record['branch_prefix_length'] == (record['initial_prefix_length'] +
            record['preparation_tokens'] + len(record['synthetic_closure_token_ids']))
        assert not record['ready_observed'], 'Random fixtures do not implement readiness'
        outputs, audit = evaluate_state(model, processor, state, protocol, helper)
        processor.tokenizer.force_ready = True
        ready_state = prepare(model, processor, None, protocol, 'cpu')
        assert ready_state['record']['stop_reason'] == 'ready'
        assert ready_state['record']['preparation_tokens'] == 1
        assert all(layer.keys.shape[-2] == ready_state['prefix_length'] for layer in ready_state['cache'].layers)
        processor.tokenizer.force_ready = False
    assert audit['visible_noop_max_abs_logits'] < 1e-5
    assert audit['visual_KV_noise_max_abs_logits'] == 0
    assert set(outputs) == set(protocol['arms'])
    for arm, result in outputs.items():
        if result['audited_layer_calls']:
            assert result['visual_attention_max'] == 0
    assert set(outputs['G_instruction_only']['blocked_prefix_positions']) == (
        set(record['visual_positions']) | set(range(record['initial_prefix_length'], record['branch_prefix_length'])))
    assert outputs['G_assistant_only']['blocked_prefix_positions'] == list(range(record['initial_prefix_length']))
    # Actual generated IDs are reused, including a deliberately invalid 3D token
    # fixture: no ground truth or interpretation enters the reset path.
    outcome = {'status': 'tiny_generated_ready_contract_passed',
        'trained_weights': False, 'scope': 'Implementation only, no visual capability result',
        'preparation_token_count': record['preparation_tokens'],
        'final_generated_token_consumed': True,
        'READY_stop_also_consumes_last_token': True,
        'six_conditions_executed': len(outputs), **audit}
    save(root / 'validation/TINY_CONTRACT.json', outcome)
    print(json.dumps(outcome))


if __name__ == '__main__':
    main()
