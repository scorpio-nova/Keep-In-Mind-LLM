"""Freeze fixed-prefix inputs from the final randomized greedy cohort."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.trajectory_store import iter_episode_records, episode_source_sha256
from rebuttal.cot_redaction_20261111.core import closure, parse_answers, question_ids, segments, sha, write
from rebuttal.cot_redaction_20261111.prompts import EDITOR, CHECKER

HERE = Path(__file__).resolve().parent


def main():
    selection = json.loads((ROOT / 'rebuttal/random_pairwise_selective_cyclic_20261110/MERGED_ROWS.json').read_text())
    selected = {r['episode_id']: r for r in selection if r['model'] == 'qwen3.8-27b' and r['n'] in (4, 8)}
    assert len(selected) == 20 and all(not r['repaired'] and r['regime'] == 'greedy' for r in selected.values())
    snap = Path(json.loads((ROOT / 'rebuttal/random_pairwise_v3_20261108/snapshot_latest.json').read_text())['path'])
    model_manifest = json.loads((snap / 'manifest.json').read_text())
    inputs, timing, lengths = [], [], []
    for case in iter_episode_records(snap / 'greedy/results'):
        if case['episode_id'] not in selected:
            continue
        meta, turns = case['meta'], case['turns']
        h = episode_source_sha256(meta, turns, case['status'])
        assert h == case['source_sha256'] == selected[case['episode_id']]['source_sha256']
        assert case['status']['status'] == 'complete'
        qmap = {q['query_id']: [q['object_a'], q['object_b']] for q in meta['queries']}
        history_edges = []
        batch = 0
        for i in range(3, len(turns), 2):
            answer = turns[i]
            ids = question_ids(turns[i - 1]['content'])
            expected = parse_answers(answer['content'], qmap, meta['dimension'], ids)
            raw = answer['raw_payload']
            assert raw['reasoning_complete'] and '</think>' in raw['raw_text']
            visible = [{k: t.get(k) for k in ('role', 'content', 'thinking')} for t in turns[:i + 1]]
            visible[-1]['content'] = ''
            jid = f"{meta['unit_id']}_{meta['query_order']}_turn{batch}"
            job = {'id': jid, 'episode_id': case['episode_id'], 'dimension': meta['dimension'],
                   'n': meta['n_objects'], 'objects': meta['objects'], 's0_sha256': meta['s0_sha256'],
                   'system': model_manifest['units'][0]['system'], 'batch': batch, 'query_ids': ids,
                   'query_map': qmap, 'turns': visible, 'closure': closure(meta['objects'], meta['dimension'], history_edges),
                   'source_sha256': h, 'model_id': meta['model_id']}
            job['segments'] = segments(visible)
            # Keep answer key physically separate from semantic annotation inputs.
            truth = {'id': jid, 'original_response': answer['content'], 'original_relations': expected,
                     'raw_prompt': raw['prompt'], 'prompt_token_ids': raw['prompt_token_ids'],
                     'generated_token_ids': raw['generated_token_ids'], 'raw_text': raw['raw_text'],
                     'raw_elapsed_seconds': raw['elapsed_seconds']}
            for path, data in [(HERE / 'inputs' / (jid + '.json'), job), (HERE / 'reference' / (jid + '.json'), truth)]:
                if path.exists():
                    assert json.loads(path.read_text()) == data
                else:
                    write(path, data)
            inputs.append({'id': jid, 'sha256': sha(job), 'closure_status': job['closure']['status'],
                           'dim': meta['dimension'], 'n': meta['n_objects'], 'batch': batch})
            timing.append(raw['elapsed_seconds'])
            lengths.append(sum(len(t.get('thinking') or '') for t in visible))
            history_edges += expected
            batch += 1
    assert len(inputs) == 70
    # Four first-query contexts are a balanced pilot; other contexts remain frozen.
    pilot = [r['id'] for r in inputs if r['batch'] == 0 and '_random_00_' in r['id']]
    assert len(pilot) == 4
    code = [p for p in HERE.glob('*.py') if p.name != 'prepare.py'] + [Path(__file__)]
    manifest = {'protocol': 'closure_extra_adopted_cot_fixed_prefix_v1', 'authorization': 'User approved plan and requested execution 2026-11-11',
                'source_dataset': 'random_pairwise_selective_cyclic_20261110 final greedy',
                'source_snapshot': str(snap), 'models': {'qwen3.8-27b': model_manifest['models']['qwen3.8-27b']},
                'inputs': sorted(inputs, key=lambda r: r['id']), 'pilot_ids': sorted(pilot),
                'unique_s0': len({r['s0_sha256'] for p in (HERE / 'inputs').glob('*.json') for r in [json.loads(p.read_text())]}),
                'editor': {'model': 'mimo-v2.6-pro', 'temperature': 0, 'max_tokens': 16384, 'system_sha256': sha(EDITOR)},
                'checker': {'model': 'mimo-v2.6-pro', 'temperature': 0, 'max_tokens': 8192, 'system_sha256': sha(CHECKER), 'independent_call': True},
                'continuation': {'dtype': 'bfloat16', 'backend': 'native_transformers', 'do_sample': False,
                                 'temperature': 0, 'top_p': 1, 'repetition_penalty': 1, 'seed': 2026,
                                 'max_new_tokens': 2048, 'reasoning_effort': 'medium', 'fresh_kv_each_call': True,
                                 'arms': ['full', 'clean'], 'context_limit': 262144},
                'timing_reference': {'full_original_turn_seconds_sum': sum(timing), 'median': statistics.median(timing),
                                     'max': max(timing), 'max_replayed_cot_chars': max(lengths)},
                'files_sha256': {p.name: __import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in code}}
    path = HERE / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        write(path, manifest)
    (HERE / 'EDITOR_PROMPT.txt').write_text(EDITOR)
    (HERE / 'CHECKER_PROMPT.txt').write_text(CHECKER)
    print(json.dumps({'jobs': len(inputs), 'unique_s0': manifest['unique_s0'], 'pilot_ids': pilot,
                      'history_status': {s: sum(r['closure_status'] == s for r in inputs) for s in ('ok', 'conflicting')},
                      'timing_reference': manifest['timing_reference']}, indent=2))


if __name__ == '__main__':
    main()
