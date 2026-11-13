"""Exact raw-prefix replay for native/vLLM models, gated by original-label replay."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import write, parse_answers


def replace_body(raw_body, original, cleaned):
    if original == cleaned:
        return raw_body
    if raw_body == original:
        return cleaned
    if raw_body.strip() != (original or '').strip():
        raise ValueError('Stored CoT does not match the actual raw-prompt thinking block')
    leading = raw_body[:len(raw_body) - len(raw_body.lstrip())]
    trailing = raw_body[len(raw_body.rstrip()):]
    return leading + (cleaned or '').strip() + trailing


def clean_prefix(job, reference, cleaned):
    prompt = reference['raw_prompt']
    historical = [i for i, t in enumerate(job['turns'][:-1]) if t['role'] == 'assistant' and t.get('thinking') is not None]
    matches = list(re.finditer(r'<think>(.*?)</think>', prompt, re.DOTALL))
    if len(matches) != len(historical):
        raise ValueError(f'Historical thinking block count mismatch: {len(matches)} vs {len(historical)}')
    pieces, cursor = [], 0
    for match, turn_index in zip(matches, historical):
        pieces.append(prompt[cursor:match.start(1)])
        pieces.append(replace_body(match.group(1), job['turns'][turn_index]['thinking'], cleaned['turns'][turn_index]['thinking']))
        cursor = match.end(1)
    pieces.append(prompt[cursor:])
    current_body = reference['raw_text'].split('</think>', 1)[0]
    # Some models emit their own opening tag; keep it out of the body comparison.
    opening = '<think>' if current_body.startswith('<think>') else ''
    current_body = current_body[len(opening):]
    current = replace_body(current_body, job['turns'][-1].get('thinking') or '', cleaned['turns'][-1].get('thinking') or '')
    return ''.join(pieces) + opening + current + '</think>' + reference.get('boundary_whitespace', '')


class Runtime:
    def __init__(self, name, spec, manifest):
        import torch
        import transformers
        self.torch, self.name, self.spec = torch, name, spec
        self.tok = transformers.AutoTokenizer.from_pretrained(spec['path'], trust_remote_code=True, local_files_only=True)
        self.kind = 'vllm' if spec['original_backend'] == 'vllm' else 'native'
        if self.kind == 'vllm':
            from vllm import LLM
            jobs = [r for r in manifest['inputs'] if r['model'] == name]
            maximum = 0
            for r in jobs:
                ref = json.loads((HERE / 'reference' / (r['id'] + '.json')).read_text())
                maximum = max(maximum, len(ref['prompt_token_ids']) + len(ref['generated_token_ids']) + 2048)
            # Smaller service capacity never truncates inputs and leaves the same fixed response budget.
            length = min(spec['context_limit'], ((maximum + 1023) // 1024) * 1024)
            kw = dict(model=spec['path'], tokenizer=spec['path'], trust_remote_code=True, dtype='bfloat16',
                      tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=.90, seed=2026,
                      max_model_len=length, max_num_seqs=1, max_num_batched_tokens=8192,
                      enable_chunked_prefill=True, enable_prefix_caching=False, generation_config='vllm')
            if name.startswith('ouro'):
                kw['hf_overrides'] = dict(total_ut_steps=4, early_exit_threshold=1.0)
            self.model = LLM(**kw)
            self.environment = dict(backend='vllm', versions=dict(torch=torch.__version__, transformers=transformers.__version__), engine_parameters=kw)
        else:
            if name == 'qwen3.8-27b':
                loader = transformers.Qwen3_5ForConditionalGeneration
            elif name == 'qwen122':
                loader = transformers.Qwen3_5MoeForConditionalGeneration
            else:
                loader = transformers.AutoModelForCausalLM
            kw = dict(local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
            if torch.cuda.device_count() > 1:
                kw.update(device_map='balanced', max_memory={i: '74GiB' for i in range(torch.cuda.device_count())})
            self.model = loader.from_pretrained(spec['path'], **kw).eval()
            if torch.cuda.device_count() == 1:
                self.model.to('cuda')
            if hasattr(self.model, 'hf_device_map'):
                assert all(str(v) not in ('cpu', 'disk') for v in self.model.hf_device_map.values())
            self.device = self.model.get_input_embeddings().weight.device
            eos = self.model.generation_config.eos_token_id or self.tok.eos_token_id
            self.eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
            self.environment = dict(backend='native', versions=dict(torch=torch.__version__, transformers=transformers.__version__),
                                    device_map={k: str(v) for k, v in getattr(self.model, 'hf_device_map', {}).items()})
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def original_ids(self, ref):
        closing = self.tok.encode('</think>', add_special_tokens=False)
        tokens = ref['generated_token_ids']
        found = next((i + len(closing) for i in range(len(tokens)) if tokens[i:i + len(closing)] == closing), None)
        if found is None:
            # Non-special delimiters can merge with adjacent whitespace in BPE.
            decoded = self.tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            marker = decoded.find('</think>')
            if marker < 0:
                raise ValueError('No end-of-thinking delimiter in source tokens')
            end = marker + len('</think>')
            low, high = 1, len(tokens)
            while low < high:
                middle = (low + high) // 2
                prefix = self.tok.decode(tokens[:middle], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if len(prefix) >= end:
                    high = middle
                else:
                    low = middle + 1
            found = low
            prefix = self.tok.decode(tokens[:found], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            tail = prefix[end:]
            if tail.strip():
                raise ValueError('Thinking boundary shares a token with answer content; no answer-prefill permitted')
            ref['boundary_whitespace'] = tail
        return ref['prompt_token_ids'] + tokens[:found]

    def generate(self, jid, arm, ids):
        path = HERE / 'continuations' / arm / (jid + '.json')
        if path.exists():
            return json.loads(path.read_text())
        if len(ids) + 2048 > self.spec['context_limit']:
            raise ValueError('Input exceeds full context; refusing truncation')
        write(HERE / 'rendered' / arm / (jid + '.json'), dict(input_ids=ids, prompt=self.tok.decode(ids, skip_special_tokens=False), fresh_kv=True))
        started = time.monotonic()
        if self.kind == 'vllm':
            from vllm import SamplingParams
            result = self.model.generate([dict(prompt_token_ids=ids)], SamplingParams(temperature=0, top_p=1, top_k=-1,
                    repetition_penalty=1, max_tokens=2048, seed=2026, skip_special_tokens=False), use_tqdm=False)[0].outputs[0]
            generated, finish, text = list(result.token_ids), result.finish_reason, result.text
        else:
            torch = self.torch
            torch.manual_seed(2026)
            tensor = torch.tensor([ids], device=self.device)
            with torch.inference_mode():
                output = self.model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), do_sample=False,
                    max_new_tokens=2048, repetition_penalty=1, use_cache=True, eos_token_id=self.eos,
                    pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos[0])
            generated = output[0, len(ids):].tolist()
            finish = 'stop' if generated and generated[-1] in self.eos else 'length'
            text = self.tok.decode(generated[:-1] if finish == 'stop' else generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        value = dict(id=jid, model=self.name, arm=arm, text=text, generated_token_ids=generated,
                     input_tokens=len(ids), output_tokens=len(generated), elapsed_seconds=time.monotonic() - started,
                     finish_reason=finish, fresh_kv=True, do_sample=False, seed=2026,
                     model_revision=self.spec['revision'], environment=self.environment)
        write(path, value)
        return value


def agreement(job, ref, value):
    if value['finish_reason'] != 'stop':
        return 0, max(1, len(job['query_ids']))
    if ref['original_relations'] is None:
        return int(value['text'] == ref['original_response']), 1
    try:
        parsed = parse_answers(value['text'], job['query_map'], job['dimension'], job['query_ids'])
    except Exception:
        return 0, len(job['query_ids'])
    original = {tuple(r[:2]): r[2] for r in ref['original_relations']}
    return sum(original[tuple(r[:2])] == r[2] for r in parsed), len(parsed)


def worker(name):
    import fcntl
    lockpath = HERE / 'model_locks' / (name + '.lock')
    lockpath.parent.mkdir(exist_ok=True)
    lock = lockpath.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    spec = manifest['models'][name]
    statepath = HERE / 'workers' / (name + '.json')
    def state(phase, **kwargs):
        write(statepath, dict(phase=phase, pid=os.getpid(), model=name, at=time.time(), **kwargs))
    state('loading_model')
    rt = Runtime(name, spec, manifest)
    state('roundtrip_gate')
    pilots = []
    for jid in spec['pilot_ids']:
        job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
        ref = json.loads((HERE / 'reference' / (jid + '.json')).read_text())
        original_ids = rt.original_ids(ref)
        # Test unedited raw reconstruction before any intervention.
        text = clean_prefix(job, ref, dict(turns=job['turns']))
        assert rt.tok.encode(text, add_special_tokens=False) == original_ids, 'Raw token-prefix roundtrip failed'
        value = rt.generate(jid, 'full', original_ids)
        correct, count = agreement(job, ref, value)
        pilots.append(dict(id=jid, matched=correct, total=count))
    total = sum(r['total'] for r in pilots)
    score = sum(r['matched'] for r in pilots) / total if total else 0
    gate = dict(model=name, pilots=pilots, match=score, passed=score >= .95,
                text_token_roundtrip=True, at=time.time())
    write(HERE / 'gates' / (name + '.json'), gate)
    if not gate['passed']:
        state('gate_failed', gate=gate)
        return
    pending = [r for r in manifest['inputs'] if r['model'] == name]
    settled = {}
    last_progress = time.monotonic()
    deadline = time.monotonic() + 24 * 3600
    while pending and time.monotonic() < deadline:
        progress = False
        for row in list(pending):
            jid = row['id']
            p = HERE / 'cleaned' / (jid + '.json')
            if not p.exists():
                continue
            clean = json.loads(p.read_text())
            if clean['status'] != 'passed':
                settled[jid] = clean['status']
                pending.remove(row)
                progress = True
                continue
            try:
                job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
                ref = json.loads((HERE / 'reference' / (jid + '.json')).read_text())
                full = rt.original_ids(ref)
                for arm, ids in [('full', full), ('clean', rt.tok.encode(clean_prefix(job, ref, clean), add_special_tokens=False))]:
                    state('generating', job=jid, arm=arm, completed=len(settled), pending=len(pending))
                    rt.generate(jid, arm, ids)
                settled[jid] = 'complete'
            except Exception as exc:
                settled[jid] = 'generation_error'
                write(HERE / 'errors' / (jid + '.json'), dict(error=repr(exc), traceback=traceback.format_exc(), at=time.time()))
            pending.remove(row)
            progress = True
        state('waiting_annotations' if pending else 'completed', settled=settled, pending=len(pending), gate=gate)
        if progress:
            last_progress = time.monotonic()
        if pending and not progress:
            if time.monotonic() - last_progress >= 45:
                state('yielded_waiting_annotations', settled=settled, pending=len(pending), gate=gate)
                return
            time.sleep(5)
    state('completed' if not pending else 'deadline', settled=settled, pending=len(pending), gate=gate)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    args = p.parse_args()
    try:
        worker(args.model)
    except Exception as exc:
        write(HERE / 'workers' / (args.model + '.json'), dict(phase='failed', error=repr(exc), traceback=traceback.format_exc(), at=time.time(), pid=os.getpid()))
        raise
