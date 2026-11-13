"""Freeze all six authorized models at N4/N8; never regenerate a source world."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.trajectory_store import iter_episode_records, episode_source_sha256
from rebuttal.cot_redaction_20261111.core import closure, parse_answers, question_ids, segments, sha, write
from rebuttal.cot_redaction_20261111.prompts import EDITOR, CHECKER

MODELS = ['qwen3-4b-thinking', 'qwen3.8-27b', 'ouro-2.6b-thinking', 'nemotron-nano-9b', 'nanbeige33', 'qwen122']


def main():
    snap = Path(json.loads((ROOT / 'rebuttal/random_pairwise_v3_20261108/snapshot_latest.json').read_text())['path'])
    old = json.loads((snap / 'manifest.json').read_text())
    strong = json.loads((ROOT / 'experiments/strong_randomized_v3_20261109/manifest.json').read_text())
    merged = json.loads((ROOT / 'rebuttal/random_pairwise_selective_cyclic_20261110/MERGED_ROWS.json').read_text())
    selection = {(r['model'], r['unit'], r['order']): r for r in merged if r['model'] in MODELS and r['n'] in (4, 8)}
    assert len(selection) == 120 and all(not r['repaired'] for r in selection.values())
    units = {u['id']: u for u in json.loads((ROOT / 'rebuttal/random_pairwise_selective_cyclic_20261110/REPAIR_PLAN.json').read_text())['full_units']}
    model_specs = {}
    for model in MODELS:
        if model in old['models']:
            s = old['models'][model]
            model_specs[model] = dict(path=s['model_path'], revision=s['model_revision'], implementation=s['prompt_format'],
                                     context_limit=old['context_limits'][model], original_backend=s['backend'],
                                     recurrent_steps=s.get('recurrent_steps'))
        else:
            s = strong['models'][model]
            model_specs[model] = dict(path=s['path'], revision=s['revision'], implementation=model,
                                     context_limit=s['context_limit'], original_backend='native', recurrent_steps=None)
    cases = []
    for c in iter_episode_records(snap / 'greedy/results'):
        m = c['meta']
        key = m['model_id'], m['unit_id'], m['query_order']
        if key not in selection:
            continue
        assert episode_source_sha256(m, c['turns'], c['status']) == c['source_sha256'] == selection[key]['source_sha256']
        cases.append((key, c['turns'], c['status']['status'], c['source_sha256'], m['s0_sha256']))
    for p in (HERE / 'strong_source/greedy/results').glob('*/*.json'):
        c = json.loads(p.read_text())
        key = c['model'], c['unit_id'], c['branch']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == selection[key]['source_sha256']
        turns = [dict(t, thinking=t.get('reasoning_content')) for t in c['turns']]
        cases.append((key, turns, c['status'], selection[key]['source_sha256'], c['s0_sha256']))
    assert len(cases) == 120
    inventory, exclusions = [], []
    for (model, unitid, branch), turns, source_status, source_hash, s0 in cases:
        unit = units[unitid]
        b = next(b for b in unit['branches'] if b['name'] == branch)
        assert [t['content'] for t in turns if t['role'] == 'user'] == ([unit['initial_prompt']] + b['prompts'])[:sum(t['role'] == 'user' for t in turns)]
        qmap = {q['query_id']: [q['object_a'], q['object_b']] for q in b['queries']}
        edges, history_valid = [], True
        for batch in range(len(b['prompts'])):
            jid = f'{model}__{unitid}__{branch}__turn{batch}'
            i = 3 + batch * 2
            reason = None
            if i >= len(turns):
                reason = 'source_turn_missing'
            elif not history_valid:
                reason = 'previous_public_response_unparseable'
            else:
                answer = turns[i]
                raw = answer.get('raw_payload') or answer
                if not raw.get('reasoning_complete') or raw.get('finish_reason') != 'stop' or '</think>' not in raw.get('raw_text', ''):
                    reason = 'source_thinking_incomplete'
            if reason:
                exclusions.append(dict(id=jid, model=model, reason=reason, source_status=source_status))
                continue
            visible = [{k: t.get(k) for k in ('role', 'content', 'thinking')} for t in turns[:i + 1]]
            visible[-1]['content'] = ''
            k = closure(unit['objects'], unit['dimension'], edges)
            query_ids = question_ids(turns[i - 1]['content'])
            job = dict(id=jid, model=model, unit=unitid, branch=branch, batch=batch, dimension=unit['dimension'],
                       n=unit['n_objects'], objects=unit['objects'], query_map=qmap, query_ids=query_ids,
                       system=unit['system'], turns=visible, closure=k, segments=segments(visible),
                       source_sha256=source_hash, s0_sha256=s0)
            try:
                original_relations = parse_answers(answer['content'], qmap, unit['dimension'], query_ids)
            except (ValueError, KeyError, TypeError):
                original_relations = None
                history_valid = False
            ref = dict(id=jid, original_response=answer['content'], original_relations=original_relations,
                       raw_prompt=raw['prompt'], prompt_token_ids=raw['prompt_token_ids'], raw_text=raw['raw_text'],
                       generated_token_ids=raw['generated_token_ids'])
            for path, data in [(HERE / 'inputs' / (jid + '.json'), job), (HERE / 'reference' / (jid + '.json'), ref)]:
                if path.exists():
                    assert json.loads(path.read_text()) == data
                else:
                    write(path, data)
            inventory.append(dict(id=jid, model=model, dim=unit['dimension'], n=unit['n_objects'], batch=batch,
                                  source_sha256=source_hash, input_sha256=sha(job), closure_status=k['status'],
                                  original_response_parseable=original_relations is not None, s0_sha256=s0))
            if original_relations:
                edges += original_relations
    # Original prompts plus a precise generic-header clarification. Freeze before any formal calls.
    editor = EDITOR + '\nA header such as "Let me recall my arrangement:" or "This is my arrangement; I will reply READY" contains no concrete relation by itself: label generic unless its actual wording encodes a position or transformation. Empty relations on a generic header are not ambiguity. Keep reasons under 12 words; do not repeat segment text.\n'
    checker = CHECKER + '\nBare recall/adoption headers without encoded positions are generic, unless they themselves supply a relation or transformation. Whole-line deletion is permitted only when concrete extra relations occur on that line. Keep reason brief.\n'
    (HERE / 'editor_prompt.txt').write_text(editor)
    (HERE / 'checker_prompt.txt').write_text(checker)
    models = {}
    for model in MODELS:
        rows = sorted((r for r in inventory if r['model'] == model), key=lambda r: r['id'])
        pilot = []
        for dim in (1, 2):
            for n in (4, 8):
                available = [r for r in rows if r['dim'] == dim and r['n'] == n and r['original_response_parseable'] and r['closure_status'] == 'ok']
                if available:
                    pilot.append(min(available, key=lambda r: (r['batch'], r['id']))['id'])
        models[model] = dict(model_specs[model], pilot_ids=pilot,
                             inputs=len(rows), s0_count=len({r['s0_sha256'] for r in rows}))
    manifest = dict(protocol='closure_extra_adopted_fixed_prefix_six_models_v2', models=models,
                    sampling='greedy_only', dimensions=[1, 2], N=[4, 8], planned_trajectories=120,
                    planned_context_slots=420, inputs=sorted(inventory, key=lambda r: r['id']), exclusions=exclusions,
                    editor=dict(model='mimo-v2.6-pro', temperature='provider_default_omitted', output_length='provider_default_omitted',
                                prompt_sha256=hashlib.sha256(editor.encode()).hexdigest()),
                    checker=dict(model='mimo-v2.6-pro', temperature='provider_default_omitted', output_length='provider_default_omitted',
                                 prompt_sha256=hashlib.sha256(checker.encode()).hexdigest(), independent_call=True),
                    continuation=dict(max_new_tokens=2048, do_sample=False, seed=2026, dtype='bfloat16',
                                      full_roundtrip_label_threshold=.95, arms=['full', 'clean'], fresh_kv=True),
                    semantic_concurrency=3, semantic_rpm=30, semantic_attempts_per_stage=2,
                    bounded_repair='one deterministic apply of checker named missed/overdeleted IDs, then one fresh independent recheck; failure stays audit_failed',
                    inference_mode='fixed_original_history; these local continuations are not independent online trajectories',
                    authorization='User explicitly requested full experiment on approved model scope 2026-11-11')
    path = HERE / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        write(path, manifest)
    write(HERE / 'PREPARATION_STATUS.json', dict(prepared=len(inventory), excluded=len(exclusions),
          normal=sum(r['closure_status'] == 'ok' for r in inventory),
          by_model={k: dict(contexts=v['inputs'], pilots=len(v['pilot_ids']), s0=v['s0_count']) for k, v in models.items()}))
    print((HERE / 'PREPARATION_STATUS.json').read_text())


if __name__ == '__main__':
    main()
