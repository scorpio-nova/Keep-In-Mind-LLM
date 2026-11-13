#!/usr/bin/env python3
"""Read-only evidence audit; write separate summaries, never alter experiment data.

Case copies preserve visible text and selected generation fields, not full wire
payloads. Counts from these copies are explicitly separated from raw GLM JSONL.
Shared S0 turns count once per trajectory in trajectory statistics, not as calls.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sample_tags import decode_answer, response_format_tags, query_batches
from experiments.recurrent720_20260908.api_reference_20260911.scoring import parse_answer


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(output):
    index_path = ROOT / 'visualization/cases/data/index.json'
    index = json.loads(index_path.read_text())
    rows = [r for r in index['records'] if r.get('lifecycle') != 'archived']
    assert len({r['id'] for r in rows}) == len(rows)
    groups = defaultdict(list)
    for r in rows:
        # Preserve the historical GLM arm and both independently launched Qwen arms.
        key = (r['model'], r.get('source_batch') or r['cohort'], str(r.get('replay')))
        groups[key].append(r)
    summary = []
    for (model, batch, replay), items in sorted(groups.items()):
        tags = Counter(t for r in items for t in set(r.get('generation_tags', [])))
        summary.append(dict(model=model, batch=batch, replay=replay, trajectories=len(items),
            complete=sum(r['status'] == 'complete' for r in items),
            statuses=dict(Counter(r['status'] for r in items)),
            stages=dict(Counter(r['inference_stage'] for r in items)),
            output_truncated=tags['output_truncated'], context_overflow=tags['context_overflow'],
            dead_loop=sum(r['status'] == 'output_dead_loop' for r in items),
            format_tags=dict(Counter(t for r in items for t in set(r.get('format_tags', []))))))

    format_counts = defaultdict(Counter)
    examples = defaultdict(list)
    paired = defaultdict(lambda: defaultdict(set))
    branch_s0 = defaultdict(set)
    inputs = {str(index_path.relative_to(ROOT)): sha(index_path)}
    for r in rows:
        p = ROOT / 'visualization/cases/data/cases' / (r['id'] + '.json')
        raw_bytes = p.read_bytes()
        d = json.loads(raw_bytes)
        inputs[str(p.relative_to(ROOT))] = hashlib.sha256(raw_bytes).hexdigest()
        meta = d['meta']
        assistants = [t for t in d['turns'] if t['role'] == 'assistant']
        # Actual S0 text (including user prompt) instead of trusting the case s0 ID.
        if assistants:
            user = next((t.get('content') for t in d['turns'] if t['role'] == 'user'), None)
            s0 = assistants[0]
            fingerprint = hashlib.sha256(json.dumps([user, s0.get('thinking'), s0.get('content')],
                ensure_ascii=False).encode()).hexdigest()
            rep = meta.get('rep')
            if rep is None:
                match = re.search(r'(?:^|_)r(\d+)(?:_|$)', r['episode_id'])
                if not match:
                    raise ValueError('Missing repetition identity: ' + r['episode_id'])
                rep = int(match[1])
            unit = (r['dim'], r['n'], r['lang'], r['condition'], rep)
            if r.get('replay') is not None:
                paired[(r['model'], unit)][r['replay']].add(fingerprint)
            branch_s0[(r['model'], r.get('source_batch') or r['cohort'], unit, r.get('replay'))].add(fingerprint)
        batches = query_batches(meta) if meta['branch'] == 'pairwise' else [[]]
        for turn_index, (turn, queries) in enumerate(zip(assistants[1:], batches), 1):
            text = turn.get('content') or ''
            _, tags = decode_answer(text, meta['branch'])
            tags |= response_format_tags(text, meta, queries)
            score = parse_answer(text, meta['branch'], queries, meta['objects'], meta['dimension'])
            c = format_counts[r['model']]
            c['answer_turns'] += 1
            c['invalid_json_turns'] += 'invalid_json' in tags
            c['wrapper_or_records_extracted_turns'] += 'json_surrounding_text' in tags
            c['valid_graph_turns'] += score['valid']
            c['extracted_and_valid_turns'] += score['valid'] and 'json_surrounding_text' in tags
            c['duplicate_key_turns'] += 'duplicate_json_key' in tags
            c['duplicate_key_accepted_turns'] += 'duplicate_json_key' in tags and score['valid']
            c['complete_episode_extracted_valid_turns'] += r['status'] == 'complete' and score['valid'] and 'json_surrounding_text' in tags
            for category in ['invalid_json', 'json_surrounding_text', 'duplicate_json_key']:
                if category in tags and len(examples[(r['model'], category)]) < 2:
                    examples[(r['model'], category)].append(dict(case=r['id'], turn=turn_index,
                        valid=score['valid'], path=str(p.relative_to(ROOT))))
    pair_counts = defaultdict(Counter)
    for (model, _), arms in paired.items():
        if True in arms and False in arms:
            pair_counts[model]['units_with_both_arms'] += 1
            same = len(arms[True]) == len(arms[False]) == 1 and arms[True] == arms[False]
            pair_counts[model]['identical_single_s0_units'] += same
            pair_counts[model]['nonidentical_or_multiple_s0_units'] += not same
    branch_counts = Counter(k[0] for k, v in branch_s0.items() if len(v) > 1)

    glm_path = ROOT / 'experiments/glm53_720_20260925/results/glm-5.3/episodes.jsonl'
    glm = {}
    if glm_path.exists():
        latest = {}
        with glm_path.open() as f:
            for line in f:
                record = json.loads(line)
                latest[record['episode_id']] = record
        inputs[str(glm_path.relative_to(ROOT))] = sha(glm_path)
        budgets, statuses, unique_calls, failures = Counter(), Counter(), {}, Counter()
        for d in latest.values():
            state = d.get('status', {})
            statuses[state.get('status', 'unknown')] += 1
            caps = set()
            for t in d.get('turns', []):
                if t['role'] != 'assistant':
                    continue
                raw = t.get('raw_payload') or {}
                params = raw.get('request_parameters') or {}
                cap = params.get('max_tokens', 'unknown')
                caps.add(str(cap))
                identity = raw.get('id') or hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()
                unique_calls[identity] = cap
            budgets['+'.join(sorted(caps)) or 'no_assistant'] += 1
            if state.get('status') != 'complete':
                failures[str(state.get('error') or state.get('reason') or 'unknown')[:240]] += 1
        glm = dict(trajectories=len(latest), statuses=dict(statuses), trajectory_budget_sets=dict(budgets),
            saved_unique_response_budgets=dict(Counter(str(v) for v in unique_calls.values())),
            failure_reasons=dict(failures))

    # A deterministic demonstration of a validation gap; no observed model output is invented.
    duplicate_demo = '[{"query_id":"q000","relation":"LEFT","relation":"RIGHT"}]'
    demo = parse_answer(duplicate_demo, 'pairwise', [dict(query_id='q000', object_a='A', object_b='B')], ['A','B'], 1)
    result = dict(scope='Current active published case copies; GLM-5.3 raw latest checkpoints separately',
        active_trajectories=len(rows), groups=summary, answer_format_by_model=dict(format_counts),
        paired_s0_by_model=dict(pair_counts), within_arm_units_with_multiple_s0=dict(branch_counts),
        format_examples=[dict(model=k[0], category=k[1], examples=v) for k,v in sorted(examples.items())],
        glm53=glm, synthetic_duplicate_key_probe=dict(input=duplicate_demo, scorer_result=demo),
        limitations=['Case copies omit full wire payloads; finish tags do not establish configured token limits.',
                    'Counts are trajectories or explicitly labelled answer turns, not independent requests.',
                    'Paired S0 comparison uses exact initial user/thinking/answer text; generation budgets may still differ.',
                    'GLM append-only JSONL is deduplicated by episode_id, retaining the last checkpoint.',
                    'Historical artifact hashes are observations of this workspace, not proof of original launch provenance.'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (output / 'input_hashes.json').write_text(json.dumps(inputs, indent=2)+'\n')
    fields = ['model','batch','replay','trajectories','complete','output_truncated','context_overflow','dead_loop','statuses','stages','format_tags']
    with (output / 'trajectory_audit.csv').open('w') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v for k,v in row.items()})
    print(json.dumps({k: result[k] for k in ['active_trajectories','paired_s0_by_model','within_arm_units_with_multiple_s0','glm53']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'docs/reproducibility_20260926')
    run(parser.parse_args().output)
