"""Versioned prompt, decoding and conservative loop policies; no model imports."""
import hashlib
import json
import math
import re

VERSION = 'explicit_ids_loop1000_defaults_v2'


def pair_prompt(queries, dim, lang):
    allowed = ['LEFT', 'RIGHT'] if dim == 1 else ['NW', 'NE', 'SW', 'SE']
    skeleton = json.dumps([{'query_id': qid, 'relation': '<'+'|'.join(allowed)+'>'}
                           for qid, _, _ in queries], ensure_ascii=False)
    ids = ', '.join(q[0] for q in queries)
    if lang == 'en':
        return (f'For each pair below, state the relation of the first object relative to the second '
                f'({", ".join(allowed)}).\n\n' +
                '\n'.join(f'  {qid}: {a} relative to {b}' for qid, a, b in queries) +
                f'\n\nReturn only one JSON array containing exactly {len(queries)} objects. '
                f'Use these query IDs exactly once, in this order: {ids}. '
                'Do not add, omit or renumber IDs. Replace each relation placeholder with one allowed label:\n'+skeleton)
    return (f'对下面每一对，回答第一个对象相对于第二个对象的方向（{"、".join(allowed)}）。\n\n'+
            '\n'.join(f'  {qid}: {a} 相对于 {b}' for qid, a, b in queries)+
            f'\n\n仅输出一个恰好包含{len(queries)}项的JSON数组。按顺序将以下编号各使用一次：{ids}。'
            '不要增加、遗漏或重新编号。将每个relation占位符替换为一个允许的方向标签：\n'+skeleton)


def sampling_policy(evidence, regime, backend):
    if regime == 'greedy':
        return dict(temperature=0.0, top_p=1.0, top_k=-1, min_p=0.0,
                    repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                    do_sample=False, source='controlled_greedy')
    cfg = evidence['generation_config']
    # An explicitly disabled sampler is respected. Missing do_sample in a
    # minimal HF file is not presented as a published sampling recommendation.
    disabled = cfg.get('do_sample') is False
    return dict(temperature=float(cfg.get('temperature', 1.0)),
                top_p=float(cfg.get('top_p', 1.0)), top_k=int(cfg.get('top_k', -1 if backend == 'vllm' else 50)),
                min_p=float(cfg.get('min_p', 0.0)), repetition_penalty=float(cfg.get('repetition_penalty', 1.0)),
                presence_penalty=0.0, frequency_penalty=0.0, do_sample=not disabled,
                source='checkpoint_generation_config' if 'temperature' in cfg or disabled
                else 'backend_sampling_defaults_no_checkpoint_temperature',
                generation_config_sha256=evidence['generation_config_sha256'])


def vllm_sampling(policy):
    return {k: (0.0 if k == 'temperature' and not policy['do_sample'] else policy[k])
            for k in ['temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty',
                      'presence_penalty', 'frequency_penalty']}


def detect_loop(tokens, tokenizer, expected_ids=()):
    """Stop only after >=1000 generated tokens of explicit mechanical repetition.

    Exact periodic token suffixes require >=12 full copies. Counter loops must
    consist solely of repeated relation JSON records with consecutive, entirely
    out-of-batch IDs. Valid IDs and novel reasoning are excluded from that rule.
    """
    if len(tokens) < 1000:
        return None
    tail = tokens[-8192:]
    for period in range(1, min(256, len(tail)//12)+1):
        size = max(12, math.ceil(1000/period))*period
        if size <= len(tail) and all(tail[-i] == tail[-i-period] for i in range(1, size-period+1)):
            return dict(kind='exact_token_cycle', period=period, evidence_tokens=size,
                        repeats=size//period, evidence_sha256=hashlib.sha256(json.dumps(tail[-size:]).encode()).hexdigest())
    if not expected_ids:
        return None
    # Read full records around the 1000-token boundary, then verify the span.
    text = tokenizer.decode(tail[-1800:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    pattern = re.compile(r'\{\s*"query_id"\s*:\s*"(q\d+)"\s*,\s*"relation"\s*:\s*"(LEFT|RIGHT|NW|NE|SW|SE)"\s*\}')
    matches = list(pattern.finditer(text))
    if len(matches) < 24:
        return None
    # Partial final record may contain only an id/label prefix, never prose.
    suffix = text[matches[-1].end():]
    if suffix.strip(' \n\r\t,[]') and not re.fullmatch(r'[\s,\[\]]*\{[\s"a-zA-Z_0-9:,]*', suffix):
        return None
    run = [matches[-1]]
    for match in reversed(matches[:-1]):
        nxt = run[-1]
        if text[match.end():nxt.start()].strip(' \n\r\t,[]'):
            break
        if int(match[1][1:])+1 != int(nxt[1][1:]):
            break
        run.append(match)
    run.reverse()
    if len(run) < 24 or any(x[1] in expected_ids for x in run):
        return None
    span = text[run[0].start():]
    count = len(tokenizer.encode(span, add_special_tokens=False))
    if count < 1000:
        return None
    return dict(kind='out_of_batch_json_counter_cycle', evidence_tokens=count,
                records=len(run), first_id=run[0][1], last_id=run[-1][1],
                expected_ids=list(expected_ids), evidence_sha256=hashlib.sha256(span.encode()).hexdigest())
