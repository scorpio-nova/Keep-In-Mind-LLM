#!/usr/bin/env python3
"""Verify exact input/prompt provenance, all verdicts, preserved work and UI totals."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.judge_v37_20260911.protocol import validate, VERSION, JUDGE_SYSTEM, TEMPLATE
from experiments.judge_v37_20260911.run import digest, filehash, atomic


def main():
    read = lambda p: json.loads(p.read_text())
    manifest, index, status = [read(HERE / (name + '.json')) for name in ('manifest', 'index', 'status')]
    assert status['status'] == 'complete' and status['counts'] == {'succeeded': 10053}
    assert len(index) == 10053
    prompt_sha = hashlib.sha256((JUDGE_SYSTEM + '\n\n' + TEMPLATE).encode()).hexdigest()
    assert prompt_sha == manifest['prompt_sha256'] == 'd631c7bbc44e64bfbb56918254b0f1a4e63a4894376950d6100bb857ca0baab2'
    from src.frozen_sources import verify_source_hashes
    verify_source_hashes(manifest['source_hashes'])
    assert {p.stem for p in (HERE / 'inputs').glob('*.json')} == set(index)
    assert {p.stem for p in (HERE / 'verdicts').glob('*.json')} == set(index)
    grouped = defaultdict(Counter)
    values = {}
    attempt_count = 0
    for jid, row in index.items():
        assert row['status'] == 'succeeded'
        job, value = [read(HERE / folder / (jid + '.json')) for folder in ('inputs', 'verdicts')]
        assert digest([job['system'], job['prompt']]) == row['input_sha256'] == value['input_sha256']
        assert value['task_id'] == jid and value['kind'] == row['kind']
        assert value['prompt_sha256'] == prompt_sha and value['protocol_version'] == VERSION
        assert value['judge_model'] == 'mimo-v2.5-pro'
        assert row['model'] not in manifest['excluded_models']
        assert validate(json.dumps(value['verdict']), row['kind']) == value['verdict']
        attempts = sorted((HERE / 'attempts' / jid).glob('*.json'))
        assert attempts, f'Missing raw API return: {jid}'
        attempt_count += len(attempts)
        if value.get('recovery'):
            recovery = value['recovery']
            assert filehash(HERE / recovery['source_attempt']) == recovery['source_sha256']
        values[jid] = value
        grouped[row['model']][row['kind']] += 1
        relevant = [('first_turn', value['verdict']['leak']['first_turn'])] if row['kind'] == 's0' else [
            ('following_turn', value['verdict']['leak']['following_turn']), ('revision', value['verdict']['revision'])]
        for stage, block in relevant:
            grouped[row['model']][stage + '_' + {True: 'true', False: 'false', None: 'null'}[block['detected']]] += 1
    old = read(HERE / 'archive/rpm90_before_migration/index.json')
    migrated = [r for r in old.values() if r['status'] == 'succeeded']
    assert len(migrated) == 687
    for row in migrated:
        value = values[row['id']]
        assert value['timestamp'] == row['completed_at'] and value['input_sha256'] == row['input_sha256']
    recovery = read(HERE / 'tail_recovery.json')
    assert len(recovery['preserved_verdict_sha256']) == 10047
    assert all(filehash(HERE / 'verdicts' / name) == sha for name, sha in recovery['preserved_verdict_sha256'].items())
    assert recovery['added_http_requests'] == 2 and recovery['preserved_baseline_verified']
    for model, counts in manifest['models'].items():
        assert grouped[model]['s0'] == counts['s0'] and grouped[model]['episode'] == counts['episode']
    mapping = read(HERE / 'mapping.json')
    eligible = [e for e in mapping.values() if e.get('episode_task')]
    assert len(eligible) == 8376
    assert len({e['s0_task'] for e in eligible}) == 1677
    assert all(e['episode_task'] in values and e['s0_task'] in values for e in eligible)
    case = ROOT / 'visualization/cases'
    dashboard = read(case / 'data/index.json')
    audit = dashboard['audit']['unified_judge']
    assert audit['fully_judged_trajectories'] == 8376
    assert audit['progress']['status'] == 'complete'
    assert audit['progress']['counts'] == {'succeeded': 10053}
    main_dashboard = read(ROOT / 'experiments/recurrent720_20260908/dashboard_data.json')
    assert main_dashboard['unified_judge']['progress']['status'] == 'complete'
    assert main_dashboard['unified_judge']['progress']['counts'] == {'succeeded': 10053}
    summary = dict(verified_at=time.time(), status='complete', prompt_sha256=prompt_sha,
                   total_jobs=10053, s0_jobs=1677, episode_jobs=8376, models=len(grouped),
                   batches=len(manifest['series']), preserved_migration_successes=687,
                   preserved_pre_recovery_successes=10047, raw_api_returns=attempt_count,
                   failed_jobs=0, pending_jobs=0, running_jobs=0,
                   recovery=dict(normalized_existing=4, additional_api_calls=2, max_tokens_for_additional_calls=32768),
                   per_model=dict(grouped),
                   semantic_null_policy='Completed API tasks can still return null for concrete ambiguity; null is never treated as no leak/revision.')
    atomic(HERE / 'completion_audit.json', summary)
    columns = ['model', 's0', 'episode', *[stage + '_' + value for stage in ('first_turn', 'following_turn', 'revision') for value in ('true', 'false', 'null')]]
    with (HERE / 'completion_by_model.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for model, counts in grouped.items():
            writer.writerow(dict(model=model, **{c: counts[c] for c in columns[1:]}))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
