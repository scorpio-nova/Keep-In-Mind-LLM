"""CVRR-native description and question-cache continuation, distinct from Qwen H.

The trained T4 prefill constructs a question-only replacement cache. During
description generation and later continuation there are no original visual KV
rows. Reset controls recompute exactly the same prefix IDs through the native
backbone text path with recurrent adaptation disabled.
"""
import argparse
import json
from pathlib import Path
import time

from run_ready import import_helper, ready_at_end, save, sha, surface_flags


def advance(runtime, cache, ids, start, attention_audit=None):
    import torch
    assert ids.shape[0] == 1
    length = ids.shape[1]
    device = ids.device
    positions = torch.arange(start, start + length, device=device)
    mask = torch.ones(1, start + length, dtype=torch.long, device=device)
    with runtime._recurrence_adapter_execution(False):
        hidden = runtime._decode_token_block(runtime.vl.get_input_embeddings()(ids),
            positions.view(1, 1, -1).expand(3, 1, -1), mask, mask,
            cache, positions)
    return runtime.backbone.lm_head(runtime.text_model.norm(hidden[:, -1:])).float()[:, -1]


def decode(runtime, tokenizer, cache, first_logits, prefix_length, budget, stop_ready=False):
    import torch
    ids, stop = [], 'budget'
    logits = first_logits
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')}
    initial = first_logits.detach().cpu()
    for step in range(budget):
        assert torch.isfinite(logits).all()
        token = logits.argmax(-1).reshape(1, 1)
        value = int(token.item())
        ids.append(value)
        # Every emitted token, including the last READY/EOS token, is consumed.
        logits = advance(runtime, cache, token, prefix_length + step)
        if stop_ready and ready_at_end(tokenizer.decode(ids, skip_special_tokens=True)):
            stop = 'ready'
            break
        if value in eos:
            stop = 'eos'
            break
    return ids, stop, logits, initial


def prefill_logits(model, inputs):
    import torch
    runtime = model.runtime
    upper, cache, _, _ = runtime.prefill(**inputs)
    last = inputs['question_attention_mask'].long().sum(-1) - 1
    hidden = upper[torch.arange(upper.shape[0], device=upper.device), last]
    logits = runtime.backbone.lm_head(runtime.text_model.norm(hidden)).float()
    return logits, cache


def prepare(model, image, protocol, helper):
    import torch
    inputs = model.prepare_inputs(image, protocol['observation_prompt'])
    tokenizer, runtime = model.tokenizer, model.runtime
    assert runtime._uses_question_state_interface()
    qids = inputs['question_ids']
    for name in ['image_token_id', 'vision_start_token_id', 'vision_end_token_id']:
        assert not qids.eq(getattr(runtime.config, name)).any()
    logits, cache = prefill_logits(model, inputs)
    assert {key.shape[-2] for key, _ in helper.tensors(cache)} == {qids.shape[1]}
    first_logits = logits.detach().cpu()
    generated, stop, _, _ = decode(runtime, tokenizer, cache, logits, qids.shape[1],
        protocol['preparation_max_new_tokens'], stop_ready=True)
    im_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    closure = [] if generated[-1] == im_end else [im_end]
    if closure:
        advance(runtime, cache, torch.tensor([closure], device=qids.device), qids.shape[1] + len(generated))
    prefix = torch.cat([qids, torch.tensor([generated + closure], device=qids.device)], dim=1)
    length = prefix.shape[1]
    assert {key.shape[-2] for key, _ in helper.tensors(cache)} == {length}
    suffix = tokenizer.encode('\n<|im_start|>user\n' + protocol['question'] + '<|im_end|>\n<|im_start|>assistant\n', add_special_tokens=False)
    text = tokenizer.decode(generated, skip_special_tokens=True)
    # No-op against the untouched official generator on the same description task.
    official = model.generate(**inputs, do_sample=False, max_new_tokens=min(32, len(generated)),
        eos_token_id=tokenizer.eos_token_id)[0].tolist()
    assert official == generated[:len(official)], 'Native CVRR description decode no-op failed'
    record = {'preparation': text, 'preparation_token_ids': generated, 'preparation_tokens': len(generated),
        'stop_reason': stop, 'ready_observed': ready_at_end(text), 'surface_flags': surface_flags(text),
        'ready_on_standalone_line': text.rstrip().splitlines()[-1].strip() == 'READY',
        'question_seen_during_preparation': False, 'all_emitted_tokens_consumed_into_cache': True,
        'prefix_token_ids': prefix[0].tolist(), 'initial_token_ids': qids[0].tolist(),
        'initial_prefix_length': qids.shape[1], 'branch_prefix_length': length,
        'synthetic_closure_token_ids': closure, 'suffix_token_ids': suffix,
        'visual_positions': [], 'scope': 'CVRR-native T4 replacement cache, not ordinary visual-token masking.',
        'native_generation_first_tokens_identical': True, 'official_checked_tokens': len(official)}
    return {'cache': cache, 'prefix': prefix, 'suffix': torch.tensor([suffix], device=qids.device),
        'record': record, 'first_preparation_logits': first_logits}


def answer_from_cache(runtime, tokenizer, cache, prefix, suffix, helper, budget):
    before = helper.cache_digest(cache)
    clone = helper.clone_cache(cache)
    logits = advance(runtime, clone, suffix, prefix.shape[1])
    tokens, stop, _, first = decode(runtime, tokenizer, clone, logits,
        prefix.shape[1] + suffix.shape[1], budget)
    assert helper.cache_digest(cache) == before
    return {'answer': tokenizer.decode(tokens, skip_special_tokens=True), 'answer_token_ids': tokens,
        'generated_tokens': len(tokens), 'hit_token_budget': len(tokens) == budget,
        'stop_reason': stop, 'first_answer_computed_after_intervention': True,
        'source_cache_unchanged': True, 'native_image_KV_present_during_continuation': False}, first


def run_case(model, image, protocol, helper, on_prep, on_answer):
    import torch
    from transformers.cache_utils import DynamicCache
    runtime = model.runtime
    # The full model's official path, including trained T4 recurrence.
    direct_inputs = model.prepare_inputs(image, protocol['question'])
    direct = model.generate(**direct_inputs, do_sample=False, max_new_tokens=protocol['answer_max_new_tokens'],
        eos_token_id=model.tokenizer.eos_token_id)[0].tolist()
    on_answer('C_native_direct', {'answer': model.tokenizer.decode(direct, skip_special_tokens=True),
        'answer_token_ids': direct, 'generated_tokens': len(direct),
        'hit_token_budget': len(direct) == protocol['answer_max_new_tokens'], 'scope': 'Official native CVRR image+question'})
    state = prepare(model, image, protocol, helper)
    tokenizer, prefix, suffix = model.tokenizer, state['prefix'], state['suffix']
    on_prep(state['record'])
    retained, retained_logits = answer_from_cache(runtime, tokenizer, state['cache'], prefix, suffix,
        helper, protocol['answer_max_new_tokens'])
    on_answer('C_description_KV', retained)
    # Same original text token IDs, including generated description and closure.
    reset = DynamicCache(config=runtime.text_model.config)
    advance(runtime, reset, prefix, 0)
    reset_result, _ = answer_from_cache(runtime, tokenizer, reset, prefix, suffix,
        helper, protocol['answer_max_new_tokens'])
    on_answer('C_description_reset_matched', reset_result)
    # Fresh text-only request: explicit description string, ordinary chat layout.
    text = 'Scene record:\n' + state['record']['preparation'] + '\n\n' + protocol['question']
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
        tokenize=True, add_generation_prompt=True, return_tensors='pt').to(prefix.device)
    fresh_cache = DynamicCache(config=runtime.text_model.config)
    fresh_logits = advance(runtime, fresh_cache, prompt, 0)
    fresh_ids, stop, _, _ = decode(runtime, tokenizer, fresh_cache, fresh_logits, prompt.shape[1], protocol['answer_max_new_tokens'])
    on_answer('C_description_fresh', {'answer': tokenizer.decode(fresh_ids, skip_special_tokens=True),
        'answer_token_ids': fresh_ids, 'generated_tokens': len(fresh_ids),
        'hit_token_budget': len(fresh_ids) == protocol['answer_max_new_tokens'],
        'scope': 'CVRR native backbone text-only fresh request, no image and no new recurrent prefill'})
    image_note_inputs = model.prepare_inputs(image, text)
    image_note = model.generate(**image_note_inputs, do_sample=False,
        max_new_tokens=protocol['answer_max_new_tokens'], eos_token_id=model.tokenizer.eos_token_id)[0].tolist()
    on_answer('C_image_description', {'answer': tokenizer.decode(image_note, skip_special_tokens=True),
        'answer_token_ids': image_note, 'generated_tokens': len(image_note),
        'hit_token_budget': len(image_note) == protocol['answer_max_new_tokens'],
        'scope': 'Official native CVRR image+description+question, trained T4 recurrence'})
    # A second independent prefill, then teacher-force identical emitted tokens.
    inputs = model.prepare_inputs(image, protocol['observation_prompt'])
    _, rebuilt_cache = prefill_logits(model, inputs)
    # Match the original BF16 incremental execution schedule, not a batched
    # teacher-forcing pass with different rounding. The saved token IDs stay fixed.
    begin = inputs['question_ids'].shape[1]
    for position in range(begin, prefix.shape[1]):
        advance(runtime, rebuilt_cache, prefix[:, position:position + 1], position)
    _, rebuilt_logits = answer_from_cache(runtime, tokenizer, rebuilt_cache, prefix, suffix, helper, 1)
    delta = (retained_logits - rebuilt_logits).abs().max().item()
    torch.testing.assert_close(retained_logits, rebuilt_logits, atol=1e-5, rtol=1e-5)
    return {'status': 'audit_passed', 'native_description_decode_prefix_identical': True,
        'native_description_checked_tokens': state['record']['official_checked_tokens'],
        'continuation_rebuild_noop_max_abs_logits': delta,
        'no_original_visual_rows_in_continuation_cache': True,
        'continuation_and_reset_same_prefix_token_ids': True, 'source_cache_unchanged': True,
        'question_seen_during_preparation': False,
        'scope': 'CVRR split-cache continuation; ordinary Qwen visual-KV masks do not apply.'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--helper', type=Path, required=True)
    ap.add_argument('--case-limit', type=int)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForImageTextToText
    assert transformers.__version__ == '4.57.6'
    protocol = json.loads((args.root / 'protocol.json').read_text())
    assert sha(args.data_root / 'manifest.json') == protocol['data_manifest_sha256']
    manifest = json.loads((args.data_root / 'manifest.json').read_text())
    cases = manifest['cases'][args.shard::args.num_shards]
    if args.case_limit is not None:
        cases = cases[:args.case_limit]
    output = args.root / 'results/cvrr8'
    output.mkdir(parents=True, exist_ok=True)
    assert not any(list(output.glob(c['case_id'] + '_*.json')) for c in cases), 'Refuse resampling/overwriting'
    torch.manual_seed(protocol['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForImageTextToText.from_pretrained(protocol['models']['cvrr8']['path'],
        trust_remote_code=True, dtype=torch.bfloat16, device_map='cuda:0', local_files_only=True).eval()
    assert model.runtime.config.num_workspace_steps == 4
    model.runtime.text_model.config._attn_implementation = 'eager'
    for layer in model.runtime.text_model.layers:
        layer.self_attn.config._attn_implementation = 'eager'
    helper = import_helper(args.helper)
    started = time.time()
    for index, case in enumerate(cases):
        cid = case['case_id']
        common = {'kind': 'cvrr8', 'case_id': cid, 'n_objects': case['n_objects'],
            'image_sha256': case['image_sha256'], 'protocol_sha256': sha(args.root / 'protocol.json')}
        try:
            assert sha(args.data_root / case['image']) == case['image_sha256']
            image = Image.open(args.data_root / case['image']).convert('RGB')
            def on_prep(record):
                save(output / f'{cid}_preparation.json', {**common, **record, 'status': 'generated'})
            def on_answer(arm, record):
                save(output / f'{cid}_{arm}.json', {**common, **record, 'arm': arm, 'status': 'generated'})
            with torch.inference_mode():
                audit = run_case(model, image, protocol, helper, on_prep, on_answer)
            save(output / f'{cid}_audit.json', {**common, **audit})
        except Exception as error:
            save(output / f'{cid}_error.json', {**common, 'status': 'execution_error', 'error_type': type(error).__name__, 'error': str(error)})
            raise
        save(args.root / f'cvrr8_shard{args.shard}_progress.json', {'status': 'running',
            'completed_scenes': index + 1, 'elapsed_seconds': time.time() - started})
    save(args.root / f'cvrr8_shard{args.shard}_progress.json', {'status': 'generation_completed',
        'completed_scenes': len(cases), 'elapsed_seconds': time.time() - started})


if __name__ == '__main__':
    main()
