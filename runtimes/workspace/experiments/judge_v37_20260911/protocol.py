"""Use the reviewed v3.7 text verbatim; validate its new leak/revision schema."""
import json
import re
from src.judge_prompts import VERSION, JUDGE_SYSTEM, TEMPLATE, build_prompt, build_s0_prompt_with_reveal

CHANNEL = 'thinking + response'


def first_exchange(turns):
    first = []
    for turn in turns:
        first.append(turn)
        if turn['role'] == 'assistant':
            break
    return first


def incomplete_reason(detail):
    r = detail['record']
    if r['status'] != 'complete':
        return r['status']
    assistants = [t for t in detail['turns'] if t['role'] == 'assistant']
    expected = detail['code_tags'].get('expected_model_turns')
    if not assistants or (expected is not None and len(assistants) != expected):
        return 'missing_or_extra_turns'
    for t in assistants:
        if not (t.get('content') or '').strip():
            return 'empty_response'
        g = t.get('generation') or {}
        if g.get('finish_reason') in {'length', 'max_tokens', 'max_output_tokens'}:
            return 'output_truncated'
        if g.get('reasoning_complete') is False:
            return 'thinking_not_closed'
    if 'output_truncated' in r.get('generation_tags', []):
        return 'output_truncated'
    return None


def validate(text, kind):
    text = text.strip()
    if text.startswith('```'):
        text = '\n'.join(text.splitlines()[1:-1]).strip()
    value = json.loads(text)
    if set(value) != {'leak', 'revision'} or set(value['leak']) != {'first_turn', 'following_turn'}:
        raise ValueError('Wrong v3.7 top-level/stage schema')
    for block, field in [(value['leak']['first_turn'], 'span'),
                         (value['leak']['following_turn'], 'span'), (value['revision'], 'description')]:
        if set(block) != {'detected', field}:
            raise ValueError('Wrong verdict fields')
        if block['detected'] is not None and type(block['detected']) is not bool:
            raise ValueError('detected must be boolean or null')
        if block[field] in ('null', 'None', ''):
            block[field] = None
        if block[field] is not None and not isinstance(block[field], str):
            raise ValueError('Evidence must be text or null')
        if block['detected'] is True and not block[field]:
            raise ValueError('Positive verdict needs supporting text')
    if kind == 's0' and (value['leak']['following_turn']['detected'] is not None or value['revision']['detected'] is not None):
        raise ValueError('S0-only following leak and revision must be null')
    return value


def locate_evidence(text, turns, stage):
    """Locate quoted evidence for display, without inventing stricter judge rules."""
    if not text:
        return []
    candidates = [text] + re.findall(r'["“]([^"”\n]{4,})["”]', text)
    evidence, seen = [], set()
    assistants = [t for t in turns if t['role'] == 'assistant']
    for number, turn in enumerate(assistants, 1):
        if stage == 'first_turn' and number != 1 or stage == 'following_turn' and number == 1:
            continue
        for channel, field in [('thinking', 'thinking'), ('response', 'content')]:
            for quote in candidates:
                if quote in (turn.get(field) or '') and (number, channel, quote) not in seen:
                    evidence.append(dict(model_turn=number, channel=channel, quote=quote))
                    seen.add((number, channel, quote))
    return evidence
