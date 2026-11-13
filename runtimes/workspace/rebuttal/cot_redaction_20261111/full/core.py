"""Pure graph and text-edit operations; no model calls or inferred ground truth."""
import hashlib
import json
import re
from pathlib import Path


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def parse_answers(text, query_map, dimension, expected_ids):
    # Existing experiments accept both JSON arrays and standalone JSON records.
    from src.response_json import extract_pairwise_records
    try:
        rows = json.loads(text.strip())
    except ValueError:
        rows = extract_pairwise_records(text)
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError('Answer count/type mismatch')
    labels = {'LEFT', 'RIGHT'} if dimension == 1 else {'NW', 'NE', 'SW', 'SE'}
    out = []
    seen = set()
    for row in rows:
        qid, label = row['query_id'], row['relation']
        if qid not in expected_ids or qid in seen or label not in labels:
            raise ValueError('Unknown/repeated ID or illegal relation')
        seen.add(qid)
        a, b = query_map[qid]
        out.append((a, b, label))
    if seen != set(expected_ids):
        raise ValueError('Incomplete query coverage')
    return out


def question_ids(text):
    return re.findall(r'^\s*(q\d+):', text, re.MULTILINE)


def closure(objects, dimension, edges):
    facts = set()
    for a, b, label in edges:
        if a not in objects or b not in objects or a == b:
            raise ValueError('Unknown or identical objects')
        left = label == 'LEFT' if dimension == 1 else label.endswith('W')
        facts.add(('x', a, b) if left else ('x', b, a))
        if dimension == 2:
            # y is the ascending bottom-to-top ordering.
            facts.add(('y', b, a) if label.startswith('N') else ('y', a, b))
    for axis in ('x', 'y')[:dimension]:
        for middle in objects:
            for a in objects:
                for b in objects:
                    if (axis, a, middle) in facts and (axis, middle, b) in facts:
                        facts.add((axis, a, b))
        if any((axis, a, a) in facts for a in objects):
            return {'status': 'conflicting', 'facts': [], 'axis': axis}
    return {'status': 'ok', 'facts': [list(r) for r in sorted(facts)]}


def segments(turns):
    result = []
    for i, turn in enumerate(turns):
        if turn['role'] != 'assistant':
            continue
        text = turn.get('thinking') or ''
        offset = 0
        for number, line in enumerate(text.splitlines(keepends=True)):
            if line.strip():
                result.append({'id': f't{i}_l{number}', 'turn': i, 'start': offset,
                               'end': offset + len(line), 'text': line})
            offset += len(line)
    return result


def apply_annotations(job, annotation):
    spans = {s['id']: s for s in job['segments']}
    decisions = annotation['segments']
    if len(decisions) != len(spans) or {d['id'] for d in decisions} != set(spans):
        raise ValueError('Semantic annotation must cover every segment exactly once')
    if len({d['id'] for d in decisions}) != len(decisions):
        raise ValueError('Duplicate segment decision')
    known = {tuple(r) for r in job['closure']['facts']}
    names = set(job['objects'])
    delete = set()
    for decision in decisions:
        kind = decision['kind']
        if kind not in {'adopted', 'candidate', 'generic', 'ambiguous'}:
            raise ValueError('Unknown semantic class')
        relations = []
        for r in decision.get('relations', []):
            fact = (r['axis'], r['before'], r['after'])
            if fact[0] not in ('x', 'y')[:job['dimension']] or fact[1] not in names or fact[2] not in names or fact[1] == fact[2]:
                raise ValueError('Invalid normalized relation')
            relations.append(fact)
        # Missing fact extraction on an adopted relation must never become permission to keep it.
        should_delete = kind == 'ambiguous' or (kind == 'adopted' and
                         (not relations or any(r not in known for r in relations)))
        if should_delete:
            delete.add(decision['id'])
    cleaned = json.loads(json.dumps(job['turns']))
    for i, turn in enumerate(cleaned):
        original = turn.get('thinking') or ''
        doomed = sorted((spans[k] for k in delete if spans[k]['turn'] == i), key=lambda s: s['start'])
        cursor, parts = 0, []
        for span in doomed:
            if original[span['start']:span['end']] != span['text']:
                raise ValueError('Offset mismatch')
            parts.append(original[cursor:span['start']])
            cursor = span['end']
        parts.append(original[cursor:])
        if turn['role'] == 'assistant':
            turn['thinking'] = ''.join(parts) if turn.get('thinking') is not None else None
        if {k: v for k, v in turn.items() if k != 'thinking'} != {k: v for k, v in job['turns'][i].items() if k != 'thinking'}:
            raise ValueError('Non-CoT content changed')
    log = [dict(spans[k], decision=next(d for d in decisions if d['id'] == k)) for k in sorted(delete)]
    return {'turns': cleaned, 'deleted_ids': sorted(delete), 'edit_log': log,
            'source_sha256': sha(job), 'annotation_sha256': sha(annotation),
            'deterministic_checks': 'passed', 'deleted_characters': sum(len(spans[k]['text']) for k in delete)}
