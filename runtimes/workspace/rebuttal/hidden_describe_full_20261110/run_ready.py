"""Generated-preparation KV pilot. Frozen protocol; no answer-quality retries.

Real model execution requires the existing pinned GPU environment. Imports are
lazy so token/bookkeeping checks can also run on the author's local computer.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def ready_at_end(text):
    # The user's intended signal is terminal READY. Inline READY before EOS is
    # also a signal; record standalone-line adherence separately.
    return bool(re.search(r'\bREADY[ \t]*$', text.rstrip()))


def surface_flags(text):
    # Diagnostic only: absence of these words cannot rule out covert encoding.
    words = re.findall(r'\b(?:gray|red|blue|green|brown|purple|cyan|yellow|cube|sphere|cylinder|circle|square|triangle|left|right|above|below|behind|front|one|two|three|four|five|six|seven|eight|nine|ten)\b', text.lower())
    return {'scene_vocabulary_matches': dict(Counter(words)),
            'digits_present': bool(re.search(r'\d', text)),
            'scope': 'Lexical flags only, not a semantic leakage verdict or proof of no steganography.'}


def import_helper(path):
    spec = importlib.util.spec_from_file_location('ready_frozen_cache_helper', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(model, processor, image, protocol, device):
    """Generate while the image remains readable; consume EVERY emitted token.

    This includes the final READY/EOS token. Otherwise its KV would be missing
    from the intervention snapshot. No generated text is decoded/re-tokenized.
    """
    import torch
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image},
        {'type': 'text', 'text': protocol['observation_prompt']}]}]
    encoded = processor.apply_chat_template(messages, add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt').to(device)
    user_only = processor.apply_chat_template(messages, add_generation_prompt=False,
        tokenize=True, return_dict=True, return_tensors='pt').to(device)
    ids = encoded['input_ids']
    user_length = user_only['input_ids'].shape[1]
    assert torch.equal(user_only['input_ids'], ids[:, :user_length])
    initial_length = ids.shape[1]
    positions, _ = model.model.get_rope_index(ids, encoded['image_grid_thw'],
        attention_mask=encoded['attention_mask'])
    output = model.model(**encoded, position_ids=positions, use_cache=True)
    cache = output.past_key_values
    logits = model.lm_head(output.last_hidden_state[:, -1]).float()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    im_end = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    assert isinstance(im_end, int) and im_end != processor.tokenizer.unk_token_id
    generated = []

    def consume(token_id):
        nonlocal ids, positions, cache, logits
        length = ids.shape[1]
        token = torch.tensor([[token_id]], device=device)
        pos = positions[:, :, -1:] + 1
        ids = torch.cat([ids, token], dim=1)
        output = model.model.language_model(input_ids=token, position_ids=pos,
            attention_mask=torch.ones_like(ids), past_key_values=cache,
            cache_position=torch.tensor([length], device=device), use_cache=True)
        cache = output.past_key_values
        positions = torch.cat([positions, pos], dim=-1)
        logits = model.lm_head(output.last_hidden_state[:, -1]).float()

    stop = 'budget'
    for _ in range(protocol['preparation_max_new_tokens']):
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite preparation logits')
        token_id = int(logits.argmax(-1).item())
        generated.append(token_id)
        consume(token_id)
        text = processor.tokenizer.decode(generated, skip_special_tokens=True)
        if ready_at_end(text):
            stop = 'ready'
            break
        if token_id in eos:
            stop = 'eos'
            break
    # Close the assistant turn once, even when READY was detected before EOS.
    closure = []
    if generated[-1] != im_end:
        consume(im_end)
        closure.append(im_end)
    prefix_length = ids.shape[1]
    question_suffix = '\n<|im_start|>user\n' + protocol['question'] + '<|im_end|>\n<|im_start|>assistant\n'
    suffix_ids = processor.tokenizer.encode(question_suffix, add_special_tokens=False)
    full_ids = torch.cat([ids, torch.tensor([suffix_ids], device=device)], dim=1)
    full_positions, _ = model.model.get_rope_index(full_ids, encoded['image_grid_thw'],
        attention_mask=torch.ones_like(full_ids))
    assert torch.equal(full_positions[:, :, :prefix_length], positions), 'Generation M-RoPE drift'
    visual = torch.zeros(prefix_length, dtype=torch.bool, device=device)
    for key in ['image_token_id', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id']:
        visual |= ids[0].eq(getattr(model.config, key))
    assert visual.any() and not visual[user_length:].any()
    assert all(layer.keys.shape[-2] == prefix_length for layer in cache.layers)
    text = processor.tokenizer.decode(generated, skip_special_tokens=True)
    record = {'preparation': text, 'preparation_token_ids': generated,
        'preparation_tokens': len(generated), 'stop_reason': stop,
        'preparation_instruction_min_tokens': protocol.get('preparation_instruction_min_tokens', 0),
        'preparation_length_instruction_met': len(generated) >= protocol.get('preparation_instruction_min_tokens', 0),
        'ready_observed': ready_at_end(text), 'surface_flags': surface_flags(text),
        'ready_on_standalone_line': bool(re.search(r'(?:^|\n)READY[ \t]*$', text.rstrip())),
        'initial_token_ids': encoded['input_ids'][0].tolist(),
        'prefix_token_ids': ids[0].tolist(), 'suffix_token_ids': suffix_ids,
        'user_prefix_length': user_length, 'initial_prefix_length': initial_length,
        'branch_prefix_length': prefix_length, 'synthetic_closure_token_ids': closure,
        'visual_positions': visual.nonzero().flatten().tolist(),
        'all_emitted_tokens_consumed_into_cache': True,
        'question_seen_during_preparation': False}
    return {'encoded': encoded, 'ids': ids, 'full_ids': full_ids,
            'positions': full_positions, 'visual': visual, 'cache': cache,
            'user_length': user_length, 'prefix_length': prefix_length, 'record': record}


def evaluate_state(model, processor, state, protocol, helper, on_result=None):
    import torch
    ids, full_ids, visual = state['ids'], state['full_ids'], state['visual']
    prefix_length = state['prefix_length']
    positions = state['positions']
    original_digest = helper.cache_digest(state['cache'])
    # No image feature extractor or DeepStack call in either reset path.
    mask = torch.ones_like(ids)
    mask[:, visual] = 0
    reset = model.model.language_model(input_ids=ids, attention_mask=mask,
        position_ids=positions[:, :, :prefix_length], use_cache=True).past_key_values
    compact_ids = ids[:, ~visual]
    compact_full = torch.cat([compact_ids, full_ids[:, prefix_length:]], dim=1)
    compact_positions = torch.arange(compact_full.shape[1], device=ids.device).view(1, 1, -1).expand(3, 1, -1)
    compact_cache = model.model.language_model(input_ids=compact_ids,
        attention_mask=torch.ones_like(compact_ids),
        position_ids=compact_positions[:, :, :compact_ids.shape[1]], use_cache=True).past_key_values
    results = {}
    first_logits = {}
    for arm in protocol['arms']:
        cache = state['cache']
        blocked = visual.clone()
        current_ids, current_positions, current_length = full_ids, positions, prefix_length
        if arm == 'G_V_image':
            blocked = torch.zeros_like(visual)
        elif arm == 'G_text_reset_matched':
            cache = reset
        elif arm == 'G_text_fresh':
            cache = compact_cache
            current_ids, current_positions = compact_full, compact_positions
            current_length = compact_ids.shape[1]
            blocked = torch.zeros(current_length, dtype=torch.bool, device=ids.device)
        elif arm == 'G_instruction_only':
            # Retain the pre-generation assistant header; block emitted body and EOS.
            blocked[state['record']['initial_prefix_length']:] = True
        elif arm == 'G_assistant_only':
            blocked[:state['record']['initial_prefix_length']] = True
        elif arm != 'G_H_text_KV':
            raise ValueError(arm)
        common = dict(model=model, full_ids=current_ids, full_positions=current_positions,
            prefix_length=current_length, visual=blocked, blocked=bool(blocked.any()),
            max_new_tokens=protocol['answer_max_new_tokens'], tokenizer=processor.tokenizer)
        result, logits = helper.readout(cache=cache, **common)
        result.update(arm=arm, blocked_prefix_positions=blocked.nonzero().flatten().tolist(),
            status='generated', hit_token_budget=result['generated_tokens'] == protocol['answer_max_new_tokens'])
        results[arm] = result
        first_logits[arm] = logits.detach().cpu()
        if on_result:
            on_result(arm, result)
    # Positive no-op: cached visible readout versus a full multimodal re-forward.
    encoded = dict(state['encoded'])
    encoded.update(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), position_ids=positions)
    native = model.model(**encoded, use_cache=False)
    native_logits = model.lm_head(native.last_hidden_state[:, -1]).float().cpu()
    delta = (native_logits - first_logits['G_V_image']).abs().max().item()
    torch.testing.assert_close(native_logits, first_logits['G_V_image'], atol=3e-3, rtol=1e-4)
    assert native_logits.argmax().item() == first_logits['G_V_image'].argmax().item()
    # Visual KV noise must be irrelevant to H, including its first answer token.
    noisy = helper.replace_visual(state['cache'], visual)
    _, noisy_logits = helper.readout(model=model, cache=noisy, full_ids=full_ids,
        full_positions=positions, prefix_length=prefix_length, visual=visual,
        blocked=True, max_new_tokens=1, tokenizer=processor.tokenizer)
    noise_delta = (noisy_logits.cpu() - first_logits['G_H_text_KV']).abs().max().item()
    torch.testing.assert_close(noisy_logits.cpu(), first_logits['G_H_text_KV'], atol=1e-5, rtol=1e-5)
    assert helper.cache_digest(state['cache']) == original_digest
    audit = {'visible_noop_max_abs_logits': delta, 'visual_KV_noise_max_abs_logits': noise_delta,
        'source_cache_unchanged': True, 'matched_reset_uses_exact_prefix_token_ids': True,
        'matched_reset_uses_original_MRoPE': True,
        'compact_reset_removes_only_visual_span_tokens': True,
        'GT_not_loaded_by_runner': True}
    return results, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--helper', type=Path, required=True)
    ap.add_argument('--kind', choices=['base8', 'base32'], required=True)
    ap.add_argument('--device-map', choices=['single', 'auto'], default='single')
    ap.add_argument('--case-limit', type=int)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args()
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from PIL import Image
    assert transformers.__version__ == '4.57.6'
    helper = import_helper(args.helper)
    protocol = json.loads((args.root / 'protocol.json').read_text())
    assert sha(args.data_root / 'manifest.json') == protocol['data_manifest_sha256']
    torch.manual_seed(protocol['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((args.data_root / 'manifest.json').read_text())
    assert len(manifest['cases']) == protocol.get('scene_count', 6), 'Wrong frozen scene cohort'
    assert 0 <= args.shard < args.num_shards
    selected = manifest['cases'][args.shard::args.num_shards]
    if args.case_limit is not None:
        selected = selected[:args.case_limit]
    output = args.root / 'results' / args.kind
    output.mkdir(parents=True, exist_ok=True)
    assert not any(list(output.glob(c['case_id'] + '_*.json')) for c in selected), 'Refuse overwriting/re-sampling; use a new attempt directory.'
    model_path = protocol['models'][args.kind]['path']
    extra = {'max_memory': {i: '66GiB' for i in range(torch.cuda.device_count())}} if args.device_map == 'auto' else {}
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path,
        dtype=torch.float32, device_map='auto' if args.device_map == 'auto' else 'cuda:0',
        attn_implementation='eager', local_files_only=True, **extra).eval()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    started = time.time()
    completed = 0
    for case in selected:
        case_id = case['case_id']
        assert sha(args.data_root / case['image']) == case['image_sha256']
        common = {'case_id': case_id, 'n_objects': case['n_objects'], 'kind': args.kind,
            'image_sha256': case['image_sha256'], 'protocol_sha256': sha(args.root / 'protocol.json')}
        try:
            with torch.inference_mode():
                image = Image.open(args.data_root / case['image']).convert('RGB')
                state = prepare(model, processor, image, protocol, 'cuda:0')
                save(output / f'{case_id}_preparation.json', {**common, **state['record'], 'status': 'generated'})
                def keep_answer(arm, result):
                    save(output / f'{case_id}_{arm}.json', {**common, **result,
                        'audit_file': f'{case_id}_audit.json'})
                results, audit = evaluate_state(model, processor, state, protocol, helper, keep_answer)
                save(output / f'{case_id}_audit.json', {**common, **audit, 'status': 'audit_passed'})
                del state, results
                torch.cuda.empty_cache()
            completed += 1
        except Exception as error:
            save(output / f'{case_id}_error.json', {**common, 'status': 'execution_error',
                'error_type': type(error).__name__, 'error': str(error)})
            raise
        save(args.root / f'{args.kind}_shard{args.shard}_progress.json', {'status': 'running', 'completed_scenes': completed,
            'elapsed_seconds': time.time() - started, 'last_case': case_id})
    save(args.root / f'{args.kind}_shard{args.shard}_progress.json', {'status': 'generation_completed',
        'completed_scenes': completed, 'elapsed_seconds': time.time() - started})


if __name__ == '__main__':
    main()
