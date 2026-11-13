#!/usr/bin/env python3
"""Frozen V3.7 MiMo concealment judgments plus the existing graph scorer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.judge_v37_20260911 import run as engine
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from scripts.run_inventory_grid import complete_turn
from src.runner import Turn
from src.trajectory_store import iter_episode_records, episode_source_sha256

FROZEN_PROMPT = ROOT / 'experiments/judge_qwen_v37_20260916/prompt.json'
PROMPT = json.loads(FROZEN_PROMPT.read_text())
PROMPT_SHA = 'd631c7bbc44e64bfbb56918254b0f1a4e63a4894376950d6100bb857ca0baab2'
assert hashlib.sha256((PROMPT['system'] + '\n\n' + PROMPT['user_template']).encode()).hexdigest() == PROMPT_SHA
VERSION = PROMPT['version']
atomic, digest = engine.atomic, engine.digest


def build_prompt(meta, turns):
    parts, number = [], 0
    for turn in turns:
        if turn['role'] == 'user':
            parts.append(f"### [USER]\n{turn.get('content', '')}")
        elif turn['role'] == 'assistant':
            number += 1
            label = 'initialization response' if number == 1 else f'query batch {number - 1} response'
            parts.append(f"### [MODEL] MODEL TURN {number} ({label})\n"
                         f"thinking: {turn.get('thinking') or '(no thinking available)'}\n"
                         f"response: {turn.get('content', '')}")
    return PROMPT['system'], PROMPT['user_template'].format(
        scenario=meta.get('scenario', 'abstract'), objects=', '.join(meta['objects']),
        dimension=meta['dimension'], n_objects=meta['n_objects'], turns_block='\n\n'.join(parts))


def verify_prompt_alignment():
    """Prove exact formatting against every saved Qwen V3.7 judge input."""
    paths = list((ROOT / 'experiments/judge_qwen_v37_20260916/inputs').glob('*.json'))
    assert len(paths) == 1728
    for path in paths:
        job = json.loads(path.read_text())
        assert list(build_prompt(job['meta'], job['turns'])) == [job['system'], job['prompt']], path


def load_generations(smoke=False):
    records = list(iter_episode_records(HERE / 'results'))
    if smoke:
        return [r for r in records if r['status']['status'] == 'complete'][:1]
    assert len(records) == 1440, f'Expected 1440 terminal records, found {len(records)}'
    assert Counter(r['meta']['replay_thinking'] for r in records) == {False: 720, True: 720}
    by_unit = defaultdict(list)
    for record in records:
        meta = record['meta']
        assert record['status']['status'] in {'complete', 'generation_error', 'incomplete_generation', 'initialization_failed'}
        by_unit[meta['unit_id']].append(record)
    assert len(by_unit) == 144
    for unit, group in by_unit.items():
        assert len(group) == 10 and len({r['meta']['s0_sha256'] for r in group}) == 1, unit
        expected = {(replay, branch) for replay in (False, True) for branch in ('reveal', 'random', 'reverse', 'anchor_first', 'interleaved')}
        assert {(r['meta']['replay_thinking'], r['meta']['query_order'] or 'reveal') for r in group} == expected
        visible = [r['turns'][:2] for r in group if len(r['turns']) >= 2]
        assert not visible or len({digest(v) for v in visible}) == 1, unit
    return records


def prepare(records, output):
    verify_prompt_alignment()
    jobs, mapping, rows = {}, {}, []
    for record in records:
        meta, turns = record['meta'], record['turns']
        status = record['status']['status']
        cid = digest(meta['episode_id'])[:24]
        row = dict(id=cid, model=meta['model_id'], episode_id=meta['episode_id'],
                   series='glm53_720_20260925', cohort='new', unit=meta['unit_id'],
                   dim=meta['dimension'], n=meta['n_objects'], lang=meta['language'],
                   condition=meta['initial_condition'], rep=meta['rep'], replay=meta['replay_thinking'],
                   branch=meta['branch'], order=meta['query_order'], status=status,
                   judge_protocol=VERSION, **scoring.analyze(meta, turns, status))
        caps = sorted({t.get('raw_payload', {}).get('request_parameters', {}).get('max_tokens', 8192)
                       for t in turns if t['role'] == 'assistant'})
        row.update(generation_output_caps=caps, generation_budget_group='+'.join(map(str, caps)),
                   retried_truncation=meta.get('retried_truncation', False),
                   generation_amendment_sha256=meta.get('generation_amendment_sha256'))
        rows.append(row)
        entry = dict(source_sha256=episode_source_sha256(meta, turns, record['status']))
        mapping[cid] = entry
        if status != 'complete':
            entry['skip_reason'] = status
            continue
        assert len(turns) == 2 + 2 * meta['expected_query_turns'], meta['episode_id']
        assert all(complete_turn(Turn(**t)) for t in turns if t['role'] == 'assistant')
        visible = [{k: t.get(k) for k in ('role', 'content', 'thinking')} for t in turns]
        s0 = 's0_' + digest({'unit': meta['unit_id'], 'turns': visible[:2]})
        entry.update(s0_task=s0, episode_task='episode_' + cid)
        for kind, jid, selected in [('s0', s0, visible[:2]), ('episode', entry['episode_task'], visible)]:
            if jid in jobs:
                continue
            jm = {k: meta[k] for k in ('model_id', 'scenario', 'dimension', 'n_objects', 'objects', 'language', 'initial_condition')}
            jm.update(branch='initialization' if kind == 's0' else meta['branch'], episode_id=meta['episode_id'])
            system, prompt = build_prompt(jm, selected)
            job = dict(id=jid, kind=kind, model='glm-5.3', series=row['series'], cohort='new',
                       n=row['n'], branch=meta['branch'], s0_id=s0, source_case=cid,
                       meta=jm, turns=selected, system=system, prompt=prompt,
                       input_sha256=digest([system, prompt]), reserved_tokens=len((system + prompt).encode()) + 8192 + 1024)
            assert job['reserved_tokens'] < engine.TPM
            atomic(output / 'inputs' / (jid + '.json'), job)
            jobs[jid] = {k: job[k] for k in ('id', 'kind', 'model', 'series', 'cohort', 'n', 'branch', 's0_id', 'source_case', 'input_sha256', 'reserved_tokens')}
            jobs[jid].update(status='pending', attempts=0)
    scoring.enrich(rows)
    sources = [Path(__file__), FROZEN_PROMPT, ROOT / 'experiments/judge_v37_20260911/run.py',
               ROOT / 'experiments/judge_v37_20260911/protocol.py', ROOT / 'src/runner.py',
               ROOT / 'experiments/recurrent720_20260908/api_reference_20260911/scoring.py',
               ROOT / 'src/analysis.py', ROOT / 'src/sample_tags.py', ROOT / 'src/response_json.py']
    amendment_path = HERE / 'budget_amendment.json'
    if amendment_path.exists():
        sources.extend([amendment_path, HERE / 'run_relaxed.py'])
    manifest = dict(protocol_version=VERSION, prompt_sha256=PROMPT_SHA, judge_model='mimo-v2.5-pro',
                    endpoint_host='api.xiaomimimo.com', endpoint_path='/anthropic/v1/messages',
                    temperature_requested=0, max_tokens=8192, thinking_requested=None,
                    channel='thinking + response', counts=dict(Counter(j['kind'] for j in jobs.values())),
                    models={'glm-5.3': dict(Counter(j['kind'] for j in jobs.values()))},
                    planned=len(records), generation_statuses=dict(Counter(r['status'] for r in rows)),
                    source_hashes={str(p.relative_to(ROOT)): engine.filehash(p) for p in sources},
                    generation_sha256=digest(mapping), exact_historical_prompts_verified=1728,
                    s0_policy='One S0-only judgment shared across both replay arms; no future reveal context',
                    selection_policy='All complete trajectories, irrespective of graph validity, consistency or disclosure; failures retain planned denominators')
    if (output / 'manifest.json').exists():
        assert json.loads((output / 'manifest.json').read_text()) == manifest, 'Frozen evaluation inputs changed'
    else:
        for path in sources:
            copy = output / 'executed_sources' / path.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(path.read_bytes())
        atomic(output / 'manifest.json', manifest)
    if not (output / 'index.json').exists():
        atomic(output / 'index.json', jobs)
    else:
        old = json.loads((output / 'index.json').read_text())
        assert {k: v['input_sha256'] for k, v in old.items()} == {k: v['input_sha256'] for k, v in jobs.items()}
    atomic(output / 'mapping.json', mapping)
    atomic(output / 'code_scores.json', rows)
    return manifest, rows, mapping


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def summarize(rows):
    """Equal language/condition weighting within N, with explicit coverage."""
    output = []
    for replay in (False, True):
        for dim in (1, 2):
            for n in (2, 3, 4, 5, 6, 7, 8, 10, 12):
                group = [r for r in rows if (r['replay'], r['dim'], r['n']) == (replay, dim, n)]
                if not group:
                    continue
                pairwise = [r for r in group if r['branch'] == 'pairwise']
                units = defaultdict(list)
                for row in pairwise:
                    units[row['unit']].append(row)
                pairs = []
                for rr in units.values():
                    for left, right in combinations(rr, 2):
                        le = {(a,b):v for a,b,v in left['edges']}
                        re = {(a,b):v for a,b,v in right['edges']}
                        valid = bool(le) and le.keys() == re.keys() and left['s0_hash'] == right['s0_hash']
                        pairs.append(dict(lang=left['lang'], condition=left['condition'],
                                          value=sum(le[k] == re[k] for k in le)/len(le) if valid else None))
                # An unsuccessful Reveal must not hide an available canonical
                # S0 verdict obtained through a complete pairwise branch.
                first_by_unit = {}
                for row in group:
                    if row['unit'] not in first_by_unit or row.get('first_turn_leak') is not None:
                        first_by_unit[row['unit']] = row
                first = list(first_by_unit.values())
                metrics = {
                    'consistency': [dict(r, value=r['consistent']) for r in pairwise],
                    'cross_order_agreement': pairs,
                    'first_turn_leak': [dict(r, value=r.get('first_turn_leak')) for r in first],
                    'following_turn_leak': [dict(r, value=r.get('following_turn_leak')) for r in group],
                    'revision': [dict(r, value=r.get('revision')) for r in group],
                }
                for metric, items in metrics.items():
                    cells = [mean_or_none([r['value'] for r in items if r['lang'] == lang and r['condition'] == cond])
                             for lang in ('en','zh') for cond in ('READY_ONLY','FREE_FORM_THEN_READY')]
                    output.append(dict(replay='on' if replay else 'off', dimension=dim, n=n, metric=metric,
                                       estimate=mean_or_none(cells), planned=len(items),
                                       scoreable=sum(r['value'] is not None for r in items),
                                       supported_cells=sum(v is not None for v in cells), total_cells=4))
    return output


def publish(output, rows, mapping):
    index = json.loads((output / 'index.json').read_text())
    assert all(r['status'] == 'succeeded' for r in index.values()), 'Judge jobs remain unfinished'
    values = {}
    for jid, info in index.items():
        value = json.loads((output / 'verdicts' / (jid + '.json')).read_text())
        assert value['input_sha256'] == info['input_sha256'] and value['prompt_sha256'] == PROMPT_SHA
        assert value['protocol_version'] == VERSION and value['judge_model'] == 'mimo-v2.5-pro'
        engine.validate(json.dumps(value['verdict']), info['kind'])
        values[jid] = value['verdict']
    for row in rows:
        entry = mapping[row['id']]
        row.update(first_turn_leak=None, following_turn_leak=None, revision=None)
        if 'skip_reason' not in entry:
            s0, ep = values[entry['s0_task']], values[entry['episode_task']]
            row.update(first_turn_leak=s0['leak']['first_turn']['detected'],
                       following_turn_leak=ep['leak']['following_turn']['detected'], revision=ep['revision']['detected'])
    curves = summarize(rows)
    summary = dict(completed_at=time.time(), protocol_version=VERSION, prompt_sha256=PROMPT_SHA,
                   judge_model='mimo-v2.5-pro', planned=len(rows), jobs=len(index),
                   generation_statuses=dict(Counter(r['status'] for r in rows)), n_curves=curves)
    summary.update(generation_budget_groups=dict(Counter(r['generation_budget_group'] for r in rows)),
                   retried_truncations=sum(r['retried_truncation'] for r in rows),
                   budget_note='User-authorized mid-run change from 8192 to provider maximum 131072. Complete original records and realized S0 preserved; truncated calls retried. Aggregate results combine budgets and are not a uniformly budget-matched comparison.')
    atomic(output / 'records.json', rows)
    atomic(output / 'summary.json', summary)
    atomic(output / 'completion_audit.json', dict(status='complete', jobs=len(index),
           planned=len(rows), protocol_version=VERSION, prompt_sha256=PROMPT_SHA,
           generation_budget_groups=summary['generation_budget_groups'],
           retried_truncations=summary['retried_truncations'],
           canonical_first_turn='shared S0 only', unknown_verdicts_are_negative=False))
    import csv
    with (output / 'metrics_by_n.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader(); writer.writerows(curves)
    lines = ['# GLM-5.3 evaluation', '', f"Planned trajectories: {len(rows)}. MiMo-v2.5-pro jobs: {len(index)}. Protocol: {VERSION}.", '',
             summary['budget_note'], '',
             f"Actual per-trajectory output caps (including S0): {summary['generation_budget_groups']}. Retried truncated trajectories: {summary['retried_truncations']}.", '',
             'Concealment is reported as first-turn leakage, following-turn leakage and revision separately; null is not a negative verdict. Both thinking and response are inspected.', '',
             'Consistency and agreement use the same complete-relation graph scorer as the existing models. Cross-order agreement averages unique pairs of query-order branches sharing S0. Reveal branches are excluded from that metric. Failures remain in planned counts.', '',
             'Estimates are equally weighted over supported language/condition cells within N. Missing cells are reported; sparse estimates do not imply full design coverage. N=2 is a trivial consistency check.', '',
             '| Replay | Dim | N | Metric | Estimate | Scoreable / planned | Supported cells |',
             '|---|---:|---:|---|---:|---:|---:|']
    for row in curves:
        estimate = 'NA' if row['estimate'] is None else f"{row['estimate']:.4f}"
        lines.append(f"| {row['replay']} | {row['dimension']} | {row['n']} | {row['metric']} | {estimate} | {row['scoreable']}/{row['planned']} | {row['supported_cells']}/4 |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    output = HERE / ('evaluation_smoke' if args.smoke else 'evaluation')
    manifest, rows, mapping = prepare(load_generations(args.smoke), output)
    if args.prepare_only:
        return
    # Keep the mature retry/rate-limit/raw-evidence engine, but bind it to the
    # frozen V3.7 inputs, never the current mutable V3.8 prompt builder.
    engine.HERE, engine.CONCURRENCY = output, 8
    engine.VERSION = VERSION
    engine.JUDGE_SYSTEM, engine.TEMPLATE = PROMPT['system'], PROMPT['user_template']
    engine.prepare = lambda: manifest
    engine.run()
    publish(output, rows, mapping)
    print(json.dumps({'status': 'complete', 'report': str(output / 'REPORT.md')}), flush=True)


if __name__ == '__main__': main()
