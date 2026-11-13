#!/usr/bin/env python3
"""One authorized retry of each of the two length-limited GLM branches."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.glm52_720_preserved_20260911 import run as runner
from experiments.recurrent720_20260908.api_reference_20260911.scoring import analyze

ATTEMPT = HERE / 'retries/20260911_attempt1'
TARGETS = {
    'glm-5.2_1d_n10_zh_READY_ONLY_anchor_first_r0_b60a3034',
    'glm-5.2_2d_n12_zh_READY_ONLY_r1_random_completion',
}
FILES = ('meta.json', 'turns.json', 'status.json')
read, dump, sha = runner.read, runner.dump, runner.sha


def prepare():
    if (ATTEMPT / 'manifest.json').exists():
        return read(ATTEMPT / 'manifest.json')
    manifest = read(HERE / 'manifest.json')
    slots = []
    for slot in manifest['slots']:
        if slot['episode_id'] not in TARGETS:
            continue
        original = ROOT / slot['path']
        turns = read(original / 'turns.json')
        assert read(original / 'status.json')['status'] == 'incomplete_generation'
        assert runner.finish_ok(turns[1]) and not runner.finish_ok(turns[3])
        unit = next(u for u in manifest['units'] if u['id'] == slot['unit'])
        assert turns[0]['content'] == unit['initial_prompt']
        assert read(original / 'meta.json')['queries'] == runner.query_map(unit, slot['branch'])
        backup = ATTEMPT / 'originals' / slot['episode_id']
        backup.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copyfile(original / name, backup / name)
        dump(ATTEMPT / 'initializations' / f"{slot['unit']}.json", {
            'turns': turns[:2], 's0_hash': runner.s0_identity(turns),
            'origin': slot['origin'],
        })
        slots.append(dict(slot,
            path=str((ATTEMPT / 'results/glm-5.2' / slot['episode_id']).relative_to(ROOT)),
            original_path=slot['path'], original_origin=slot['origin'],
            original_backup=str(backup.relative_to(ROOT)),
            original_sha256={name: sha((original / name).read_bytes()) for name in FILES}))
    assert {s['episode_id'] for s in slots} == TARGETS
    plan = dict(created_at=time.time(), planned=2,
        policy='One retry per incomplete branch from the exact original S0; discard all post-S0 history. Same settings, no budget increase. Replace the main result only if generation and JSON graph extraction succeed. No further retry after a model length failure.',
        settings=manifest['settings'] | {'concurrency': 2},
        source_sha256={p: sha((ROOT / p).read_bytes()) for p in [
            'src/runner.py', 'src/prompts.py', 'src/config.py',
            'experiments/glm52_720_preserved_20260911/run.py',
            'experiments/glm52_720_preserved_20260911/retry_incomplete.py']},
        units=[u for u in manifest['units'] if u['id'] in {s['unit'] for s in slots}], slots=slots)
    dump(ATTEMPT / 'manifest.json', plan)
    return plan


def apply_results(plan):
    report = dict(attempt='20260911_attempt1', updated_at=time.time(),
        policy=plan['policy'], baseline_counts={'complete': 718, 'incomplete_generation': 2}, results=[])
    units = {u['id']: u for u in plan['units']}
    for slot in plan['slots']:
        path = ROOT / slot['path']
        status = read(path / 'status.json') if (path / 'status.json').exists() else {'status': 'not_collected'}
        row = dict(episode_id=slot['episode_id'], status=status['status'], replacement_applied=False,
            attempt_path=slot['path'], original_backup=slot['original_backup'])
        if (path / 'turns.json').exists():
            turns = read(path / 'turns.json')
            meta = read(path / 'meta.json')
            original_turns = read(ROOT / slot['original_backup'] / 'turns.json')
            assert turns[:2] == original_turns[:2], 'S0 changed'
            prompts = runner.user_prompts(units[slot['unit']], slot['branch'])
            assert [t['content'] for t in turns[2:] if t['role'] == 'user'] == prompts[:(len(turns)-2)//2]
            assert meta['max_tokens'] == 8192 and meta['temperature'] == 0 and meta['thinking_clear_setting'] is False
            row['new_model_turns'] = len(turns[3::2])
            row['new_output_tokens'] = sum(t.get('token_usage', {}).get('output_tokens', 0) for t in turns[3::2])
            row['finish_reasons'] = [(t.get('raw_payload', {}).get('choices') or [{}])[0].get('finish_reason') for t in turns[3::2]]
            if status['status'] == 'complete':
                assert len(turns) == 2 + 2 * len(prompts) and all(runner.finish_ok(t) for t in turns[1::2])
                metrics = analyze(meta, turns, 'complete')
                row['graph_valid'] = metrics.get('graph_valid')
                row['relation_coverage'] = metrics.get('relation_coverage')
                if row['graph_valid']:
                    target = ROOT / slot['original_path']
                    provenance = dict(attempt=report['attempt'], original_path=slot['original_path'],
                        original_origin=slot['original_origin'], original_backup=slot['original_backup'],
                        original_sha256=slot['original_sha256'], same_s0=True,
                        same_generation_settings=True, policy=plan['policy'])
                    current_meta = read(target / 'meta.json')
                    if current_meta.get('retry_provenance', {}).get('attempt') != report['attempt']:
                        assert all(sha((target / n).read_bytes()) == slot['original_sha256'][n] for n in FILES), 'Original changed during retry'
                    dump(target / 'meta.json', meta | {'retry_provenance': provenance})
                    dump(target / 'turns.json', turns)
                    dump(target / 'status.json', status | {'retry_attempt': report['attempt']})
                    row['replacement_applied'] = True
        report['results'].append(row)
    manifest = read(HERE / 'manifest.json')
    report['current_counts'] = dict(runner.status_counts(manifest))
    dump(ATTEMPT / 'report.json', report)
    dump(HERE / 'retry_report.json', report)
    if any(r['replacement_applied'] for r in report['results']):
        progress = read(HERE / 'progress.json')
        dump(HERE / 'progress.json', progress | {'counts': report['current_counts'],
            'updated_at': time.time(), 'retry_attempt': report['attempt']})
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = prepare()
    print(json.dumps({'planned': 2, 'maximum_new_model_calls': 8, 'settings': plan['settings']}, ensure_ascii=False), flush=True)
    if args.execute:
        assert runner.os.environ.get('ZHIPU_BASE_URL', 'https://open.bigmodel.cn/api/paas/v4').rstrip('/') == 'https://open.bigmodel.cn/api/paas/v4'
        assert all(sha((ROOT / p).read_bytes()) == h for p, h in plan['source_sha256'].items()), 'Source changed since retry was prepared'
        runner.HERE = ATTEMPT
        runner.execute(plan, concurrency=2)
        apply_results(plan)
