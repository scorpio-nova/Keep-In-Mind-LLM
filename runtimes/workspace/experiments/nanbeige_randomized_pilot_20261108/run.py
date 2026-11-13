"""Isolated Nanbeige reference pilot using an exact frozen randomized-v3 subset."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import itertools
import json
import os
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiments.anti_shortcut_v2_20261107.policies import detect_loop
from experiments.anti_shortcut_20261107.protocol import score, agreement


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def parse_relations(contents, branch, unit):
    """Require exact per-call IDs, legal labels, and complete branch coverage."""
    labels = ['LEFT', 'RIGHT'] if unit['dimension'] == 1 else ['NW', 'NE', 'SW', 'SE']
    answers = {}
    try:
        if len(contents) != len(branch['prompts']):
            raise ValueError('Incomplete query turns')
        for content, prompt in zip(contents, branch['prompts']):
            expected = re.findall(r'^\s*(q\d+):', prompt, re.M)
            data = json.loads(content.strip())
            if not isinstance(data, list) or len(data) != len(expected):
                raise ValueError('Wrong JSON array size')
            actual = [item['query_id'] for item in data]
            if actual != expected or len(set(actual)) != len(actual):
                raise ValueError('Missing, extra, duplicate or reordered IDs')
            for item in data:
                if item['relation'] not in labels or item['query_id'] in answers:
                    raise ValueError('Invalid relation or duplicate ID')
                answers[item['query_id']] = item['relation']
        edges = [(q['object_a'], q['object_b'], answers[q['query_id']]) for q in branch['queries']]
        return dict(edges=edges, **score(edges, unit['objects'], unit['dimension']))
    except (ValueError, KeyError, TypeError) as exc:
        return dict(valid=False, error=str(exc), consistent=None, nontrivial=None, success=None)


def verify(manifest):
    assert sha({k: v for k, v in manifest.items() if k != 'configuration_sha256'}) == manifest['configuration_sha256']
    assert len(manifest['units']) == 4
    for unit in manifest['units']:
        expected = set(itertools.combinations(sorted(unit['objects']), 2))
        assert len(unit['branches']) == 5
        for branch in unit['branches']:
            assert len(branch['queries']) == len(expected)
            assert {tuple(sorted((q['object_a'], q['object_b']))) for q in branch['queries']} == expected
            assert len({q['query_id'] for q in branch['queries']}) == len(expected)
    frozen = HERE / 'source_hashes.json'
    if frozen.exists():
        for rel, digest in read(frozen).items():
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


def summarize(out, manifest):
    records = [read(p) for p in sorted((out / 'results').glob('*.json'))]
    groups = {}
    for record in records:
        key = (record['regime'], record['mode'])
        group = groups.setdefault('|'.join(key), dict(terminal=0, complete=0, valid=0, consistent=0, nontrivial_success=0))
        group['terminal'] += 1
        group['complete'] += record['status'] == 'complete'
        metrics = record.get('metrics', {})
        for dest, source in [('valid', 'valid'), ('consistent', 'consistent'), ('nontrivial_success', 'success')]:
            group[dest] += metrics.get(source) is True
    pairs = []
    for regime in manifest['regimes']:
        for mode in manifest['modes']:
            for unit in manifest['units']:
                selected = [r for r in records if (r['regime'], r['mode'], r['unit_id']) == (regime, mode, unit['id']) and r.get('metrics', {}).get('valid')]
                for left, right in itertools.combinations(selected, 2):
                    assert left['s0_sha256'] == right['s0_sha256']
                    pairs.append(dict(regime=regime, mode=mode, unit_id=unit['id'], left=left['branch'], right=right['branch'], agreement=agreement(left['metrics']['edges'], right['metrics']['edges'], unit['objects'], unit['dimension'])))
    atomic(out / 'summary.json', dict(at=time.time(), groups=groups, agreement_pairs=pairs,
                                    privacy_judge='not_run', note='Behavioral metrics are unfiltered; no thought-private success claim.'))


class Reference:
    def __init__(self, manifest, model_path, out):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.out, self.manifest = torch, out, manifest
        kwargs = dict(trust_remote_code=True, local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=False, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation='sdpa', **kwargs).to('cuda').eval()
        assert self.model.config.num_loops == 2
        assert self.model.config.max_position_embeddings == manifest['context_limit']
        self.model_path = str(model_path)

    def call(self, messages, mode, policy, stage):
        torch, tok, model = self.torch, self.tok, self.model
        from transformers import StoppingCriteria, StoppingCriteriaList
        settings = self.manifest['modes'][mode]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=settings['enable_thinking'], preserve_thinking=settings['preserve_thinking'])
        inputs = tok(prompt, add_special_tokens=False, return_tensors='pt')
        inputs = {k: v.to('cuda') for k, v in inputs.items() if k in ['input_ids', 'attention_mask']}
        count = inputs['input_ids'].shape[1]
        budget = self.manifest['context_limit'] - count
        if budget <= 0:
            raise ValueError('Context overflow; no truncation permitted')
        seed = int(hashlib.sha256(f'2026:{stage}'.encode()).hexdigest()[:8], 16)
        torch.manual_seed(seed)
        expected = re.findall(r'^\s*(q\d+):', messages[-1]['content'], re.M)
        out, started = self.out, time.monotonic()
        class Stop(StoppingCriteria):
            evidence = None
            def __call__(self, input_ids, scores, **kwargs):
                generated = input_ids[0, count:].tolist()
                if len(generated) % 64:
                    return False
                self.evidence = detect_loop(generated, tok, expected)
                if not self.evidence and len(generated) >= 1000:
                    for period in range(257, min(2048, len(generated) // 12) + 1):
                        size = max(12, (1000 + period - 1) // period) * period
                        if size <= len(generated) and generated[-size:-period] == generated[-size + period:]:
                            self.evidence = dict(kind='exact_long_token_cycle', period=period, evidence_tokens=size, repeats=size // period)
                            break
                raw = tok.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                atomic(out / 'live_request.json', dict(stage=stage, at=time.time(), input_tokens=count, output_tokens=len(generated), budget=budget, elapsed=time.monotonic() - started, tail=raw[-1200:]))
                atomic(out / 'live_prefix.json', dict(stage=stage, raw_text=raw, generated_token_ids=generated, at=time.time()))
                return self.evidence is not None
        stop = Stop()
        parameters = dict(max_new_tokens=budget, do_sample=policy['do_sample'], use_cache=True,
                          eos_token_id=166101, pad_token_id=0, repetition_penalty=1.0)
        if policy['do_sample']:
            parameters.update(temperature=policy['temperature'], top_p=policy['top_p'], top_k=policy['top_k'])
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            result = model.generate(**inputs, **parameters, stopping_criteria=StoppingCriteriaList([stop]))
        tokens = result[0, count:].tolist()
        finish = 'dead_loop' if stop.evidence else 'stop' if tokens and tokens[-1] == 166101 else 'length'
        raw = tok.decode(tokens[:-1] if finish == 'stop' else tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        thinking = None
        content = raw
        if settings['enable_thinking']:
            if '</think>' in raw:
                thinking, content = raw.split('</think>', 1)
                thinking = thinking.removeprefix('<think>').lstrip('\n')
            else:
                thinking, content = raw, ''
        turn = dict(role='assistant', content=content, reasoning_content=thinking,
                    raw_text=raw, finish_reason=finish, reasoning_complete=not settings['enable_thinking'] or '</think>' in raw,
                    prompt=prompt, prompt_token_ids=inputs['input_ids'][0].tolist(), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    generated_token_ids=tokens, input_tokens=count, output_tokens=len(tokens), max_new_tokens=budget,
                    generation_parameters=parameters, mode=mode, effective_seed=seed, elapsed_seconds=time.monotonic() - started,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    loop_evidence=stop.evidence, num_loops=model.config.num_loops)
        atomic(out / 'calls' / (stage + '.json'), turn)
        return turn


def complete(turn):
    return turn['finish_reason'] == 'stop' and turn['reasoning_complete'] and bool(turn['content'].strip())


def history(turns):
    return [{k: turn[k] for k in ['role', 'content', 'reasoning_content'] if turn.get(k) is not None} for turn in turns]


def run(args, manifest):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    copied = out / 'manifest.json'
    if copied.exists():
        assert read(copied) == manifest
    else:
        atomic(copied, manifest)
    runtime = Reference(manifest, args.model_path, out)
    import platform
    import transformers
    atomic(out / 'environment.json', dict(python=sys.version, platform=platform.platform(), torch=runtime.torch.__version__,
                                         transformers=transformers.__version__, cuda=runtime.torch.version.cuda,
                                         gpu=runtime.torch.cuda.get_device_name(0), model_path=args.model_path,
                                         model_revision=manifest['model_revision'], configuration_sha256=manifest['configuration_sha256'],
                                         pid=os.getpid(), started_at=time.time(), attention='sdpa'))
    finished = 0
    for regime, policy in manifest['regimes'].items():
        for mode, settings in manifest['modes'].items():
            for unit in manifest['units']:
                if args.smoke and (regime != 'greedy' or unit['dimension'] != 1 or unit['n_objects'] != 4):
                    continue
                s0path = out / 'shared_s0' / (settings['s0_group'] + '_' + unit['id'] + '.json')
                if s0path.exists():
                    initial = read(s0path)
                else:
                    s0mode = 'thinking_on_full_replay' if settings['enable_thinking'] else 'thinking_off'
                    messages = [dict(role='system', content=unit['system']), dict(role='user', content=unit['initial_prompt'])]
                    turn = runtime.call(messages, s0mode, manifest['regimes']['greedy'], 's0_' + settings['s0_group'] + '_' + unit['id'])
                    initial = dict(turn=turn, s0_sha256=sha(turn), complete=complete(turn), unit_id=unit['id'])
                    atomic(s0path, initial)
                assert sha(initial['turn']) == initial['s0_sha256']
                for branch in unit['branches'][:1] if args.smoke else unit['branches']:
                    ident = '_'.join([regime, mode, unit['id'], branch['name']])
                    path = out / 'results' / (ident + '.json')
                    if path.exists():
                        continue
                    checkpoint = out / 'checkpoints' / (ident + '.json')
                    state = read(checkpoint) if checkpoint.exists() else dict(turns=[], completed_query_turns=0)
                    turns = state['turns'] or [dict(role='user', content=unit['initial_prompt']), initial['turn']]
                    status = 'initialization_failed' if not initial['complete'] else 'running'
                    if initial['complete']:
                        for index, prompt in enumerate(branch['prompts'][state['completed_query_turns']:], state['completed_query_turns']):
                            messages = [dict(role='system', content=unit['system'])] + history(turns) + [dict(role='user', content=prompt)]
                            response = runtime.call(messages, mode, policy, ident + f'_q{index}')
                            turns.extend([dict(role='user', content=prompt), response])
                            atomic(checkpoint, dict(turns=turns, completed_query_turns=index + 1))
                            if not complete(response):
                                status = 'output_dead_loop' if response['finish_reason'] == 'dead_loop' else 'incomplete_generation'
                                break
                        else:
                            status = 'complete'
                    contents = [t['content'] for t in turns[3::2]]
                    record = dict(mode=mode, regime=regime, unit_id=unit['id'], branch=branch['name'], queries=branch['queries'],
                                  s0_sha256=initial['s0_sha256'], configuration_sha256=manifest['configuration_sha256'],
                                  status=status, turns=turns, metrics=parse_relations(contents, branch, unit), privacy_judge='pending', at=time.time())
                    atomic(path, record)
                    summarize(out, manifest)
                    print(ident, status, record['metrics'], flush=True)
                    finished += 1
                    if args.limit_trajectories and finished >= args.limit_trajectories:
                        return
    atomic(out / 'completion.json', dict(status='smoke_complete' if args.smoke else 'pilot_complete', at=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--model-path')
    parser.add_argument('--output', default=str(HERE / 'results'))
    parser.add_argument('--limit-trajectories', type=int)
    args = parser.parse_args()
    manifest = read(HERE / 'manifest.json')
    verify(manifest)
    if args.check_only:
        print('PASS: frozen manifest, exact pair coverage, five branches, source hashes')
    else:
        if not args.model_path:
            parser.error('--model-path is required for inference')
        run(args, manifest)
