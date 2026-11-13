"""Stateless greedy native continuations with raw token/response evidence."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def worker(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    manifest = json.loads((HERE / 'manifest.json').read_text())
    spec = manifest['models']['qwen3.8-27b']
    assert Path(spec['model_path']).name == spec['model_revision']
    tok = AutoTokenizer.from_pretrained(spec['model_path'], local_files_only=True)
    model = None
    ids = manifest['pilot_ids'] if args.pilot else [r['id'] for r in manifest['inputs']]
    ids = [j for i, j in enumerate(ids) if i % args.shards == args.shard]
    eos = None
    status_path = HERE / 'workers' / f'{args.worker}.json'
    write(status_path, {'phase': 'waiting_for_annotations', 'pid': os.getpid(), 'jobs': len(ids), 'at': time.time()})
    deadline = time.monotonic() + args.wait_seconds
    processed = []
    while ids and time.monotonic() < deadline:
        advanced = False
        for jid in list(ids):
            clean_path = HERE / 'cleaned' / f'{jid}.json'
            if not clean_path.exists():
                continue
            cleaned = json.loads(clean_path.read_text())
            if cleaned['status'] != 'passed':
                processed.append({'id': jid, 'status': 'audit_failed'})
                ids.remove(jid)
                advanced = True
                continue
            job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
            reference = json.loads((HERE / 'reference' / (jid + '.json')).read_text())
            lockpath = HERE / 'locks' / (jid + '.lock')
            lockpath.parent.mkdir(exist_ok=True)
            with lockpath.open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if model is None:
                    write(status_path, {'phase': 'loading_model', 'pid': os.getpid(), 'at': time.time()})
                    model = Qwen3_5ForConditionalGeneration.from_pretrained(spec['model_path'], torch_dtype=torch.bfloat16,
                        local_files_only=True, attn_implementation='sdpa').to('cuda').eval()
                    eos = model.generation_config.eos_token_id or tok.eos_token_id
                    eos = list(eos) if isinstance(eos, (tuple, list)) else [eos]
                    endturn = tok.convert_tokens_to_ids('<|im_end|>')
                    if endturn not in eos:
                        eos.append(endturn)
                endthink = tok.convert_tokens_to_ids('</think>')
                generated = reference['generated_token_ids']
                if endthink not in generated:
                    raise ValueError('Original reasoning has no token boundary')
                boundary = generated.index(endthink) + 1
                full_ids = reference['prompt_token_ids'] + generated[:boundary]
                for arm, turns in [('full', job['turns']), ('clean', cleaned['turns'])]:
                    output = HERE / 'continuations' / arm / (jid + '.json')
                    if output.exists():
                        continue
                    if arm == 'full':
                        input_ids = full_ids
                    else:
                        packed = [{'role': 'system', 'content': job['system']}]
                        for turn in turns[:-1]:
                            item = {'role': turn['role'], 'content': turn['content']}
                            if turn['role'] == 'assistant':
                                item['reasoning_content'] = turn.get('thinking') or ''
                            packed.append(item)
                        prefix = tok.apply_chat_template(packed, tokenize=False, add_generation_prompt=True,
                            enable_thinking=True, preserve_thinking=True, reasoning_effort=spec['reasoning_effort'])
                        if not prefix.endswith('<think>\n'):
                            raise ValueError('Unexpected generation boundary')
                        # parse_output stores the newline that belongs to the reasoning opening tag.
                        current = turns[-1].get('thinking') or ''
                        rebuilt = prefix[:-1] + current + '</think>'
                        input_ids = tok.encode(rebuilt, add_special_tokens=False)
                        # Verify the unedited version rebuilds exactly the original token prefix.
                        original_packed = [{'role': 'system', 'content': job['system']}]
                        for turn in job['turns'][:-1]:
                            item = {'role': turn['role'], 'content': turn['content']}
                            if turn['role'] == 'assistant':
                                item['reasoning_content'] = turn.get('thinking') or ''
                            original_packed.append(item)
                        original_prefix = tok.apply_chat_template(original_packed, tokenize=False, add_generation_prompt=True,
                            enable_thinking=True, preserve_thinking=True, reasoning_effort=spec['reasoning_effort'])
                        rebuilt_original = original_prefix[:-1] + (job['turns'][-1].get('thinking') or '') + '</think>'
                        if tok.encode(rebuilt_original, add_special_tokens=False) != full_ids:
                            raise ValueError('Original token round-trip failed; refuse clean generation')
                    if len(input_ids) + 2048 > manifest['continuation']['context_limit']:
                        raise ValueError('Context overflow; no truncation')
                    write(HERE / 'rendered' / arm / (jid + '.json'), {'input_ids': input_ids,
                          'text': tok.decode(input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                          'fresh_kv': True})
                    write(status_path, {'phase': 'generating', 'pid': os.getpid(), 'job': jid, 'arm': arm,
                                        'input_tokens': len(input_ids), 'at': time.time()})
                    torch.manual_seed(2026)
                    tensor = torch.tensor([input_ids], device='cuda')
                    start = time.monotonic()
                    with torch.inference_mode():
                        sequence = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), max_new_tokens=2048,
                            do_sample=False, use_cache=True, eos_token_id=eos, pad_token_id=tok.pad_token_id or eos[0],
                            repetition_penalty=1.0)
                    answer_ids = sequence[0, len(input_ids):].tolist()
                    finish = 'stop' if answer_ids and answer_ids[-1] in eos else 'length'
                    text = tok.decode(answer_ids[:-1] if finish == 'stop' else answer_ids,
                                      skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    write(output, {'id': jid, 'arm': arm, 'text': text, 'generated_ids': answer_ids,
                          'input_tokens': len(input_ids), 'output_tokens': len(answer_ids), 'elapsed_seconds': time.monotonic() - start,
                          'finish_reason': finish, 'original_response_exact': text == reference['original_response'],
                          'torch': torch.__version__, 'transformers': transformers.__version__, 'model_revision': spec['model_revision'],
                          'attention_implementation': model.config._attn_implementation, 'request_seed': 2026,
                          'greedy': True, 'fresh_kv_each_call': True})
                    print(jid, arm, finish, len(answer_ids), flush=True)
                processed.append({'id': jid, 'status': 'complete'})
                ids.remove(jid)
                advanced = True
        if not advanced:
            time.sleep(5)
    write(status_path, {'phase': 'completed' if not ids else 'waiting_deadline', 'pid': os.getpid(),
                        'rows': processed, 'pending': ids, 'at': time.time()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--worker', default='gpu0')
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--wait-seconds', type=int, default=7200)
    worker(p.parse_args())
