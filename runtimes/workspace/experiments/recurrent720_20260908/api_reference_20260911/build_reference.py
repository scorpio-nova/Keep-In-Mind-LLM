#!/usr/bin/env python3
"""Rescore local API transcripts without calling a model or changing raw data."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REPO = RUN.parent
sys.path.insert(0, str(REPO))
from recurrent720_20260908.api_reference_20260911.scoring import analyze, digest, enrich, transcript_html

SOURCES = [
    ('opus_current', 'results_t0/claude-opus-4-8', 2, 'Opus · Aug 29–30', 'current'),
    ('glm52_current_2rep', 'results_t0/glm-5.2', 2, 'GLM-5.2 · Sep 2 · 2 reps', 'current'),
    ('glm52_current_1rep', 'results_t0/glm-5.2', 1, 'GLM-5.2 · Sep 2 · 1 rep', 'current'),
    ('glm52_archive', 'results_t0_archived/glm-5.2', 1, 'GLM-5.2 · Sep 1 · archived', 'archived'),
]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def condition(meta):
    rep = int(re.search(r'_r(\d+)_', meta['episode_id'])[1])
    return (meta['dimension'], meta['n_objects'], meta['language'], meta['initial_condition'], rep)


def slot(meta):
    return (meta['branch'], meta.get('query_order'))


def s0_identity(turns):
    first = next((t for t in turns if t['role'] == 'assistant'), {})
    return digest({'user': turns[0].get('content'), 'content': first.get('content'),
                   'thinking': first.get('thinking')})


def infer_status(meta, turns):
    assistants = [t for t in turns if t['role'] == 'assistant']
    n = len(meta.get('queries', []))
    batch = max(1, (n + 3) // 4)
    expected = 2 if meta['branch'] == 'reveal' else 1 + (n + batch - 1) // batch
    tags = []
    if len(assistants) != expected:
        tags.append('missing_or_extra_answer_turns')
    for turn in assistants:
        raw = turn.get('raw_payload') or {}
        reason = raw.get('stop_reason', raw.get('finish_reason'))
        if raw.get('choices'):
            reason = raw['choices'][0].get('finish_reason', reason)
        if reason in ('length', 'max_tokens'):
            tags.append('output_token_limit')
        if not (turn.get('content') or '').strip():
            tags.append('empty_response')
    return ('incomplete_generation' if tags else 'complete'), sorted(set(tags))


def belongs_to_batch(batch_id, timestamp):
    # Historical launch recorded at 03:46:52.309 UTC; S0 clusters are separated
    # by 27 minutes. No outcome/validity information enters this assignment.
    cutoff = datetime.fromisoformat('2026-09-02T03:46:52.309+00:00').timestamp()
    return (timestamp < cutoff if batch_id == 'glm52_current_2rep' else
            timestamp >= cutoff if batch_id == 'glm52_current_1rep' else True)


def normalized_prompt(text, objects):
    mapping = {name: f'OBJECT_{i}' for i, name in enumerate(objects)}
    return re.sub(r'\b(?:' + '|'.join(map(re.escape, objects)) + r')\b',
                  lambda m: mapping[m[0]], text)


def build():
    manifest = read(RUN / 'manifest.json')
    grid = {(u['dimension'], u['n_objects'], u['language'], u['initial_condition'], u['rep']): u
            for u in manifest['units']}
    all_records, models, audit, extras = [], [], {}, []
    file_hashes = {}
    for batch_id, root, repetitions, label, phase in SOURCES:
        loaded = []
        for mp in sorted((REPO / root).glob('*/meta.json')):
            tp = mp.with_name('turns.json')
            meta, turns = read(mp), read(tp)
            for p in (mp, tp):
                file_hashes[str(p.relative_to(REPO))] = hashlib.sha256(p.read_bytes()).hexdigest()
            first = next((t for t in turns if t['role'] == 'assistant'), {})
            if not belongs_to_batch(batch_id, first.get('timestamp', 0)):
                continue
            loaded.append({'meta': meta, 'turns': turns, 'path': mp.parent,
                           's0_timestamp': first.get('timestamp', 0), 's0_identity': s0_identity(turns)})
        assert loaded, root
        selected, surplus = loaded, []
        replay = 'api' if batch_id == 'opus_current' else phase == 'current'
        cells = defaultdict(list)
        for item in loaded:
            cells[condition(item['meta'])].append(item)
        mixed = [key for key, group in cells.items() if len({r['s0_identity'] for r in group}) > 1]
        duplicate_slots = sum(len(group) - len({slot(r['meta']) for r in group}) for group in cells.values())
        model = loaded[0]['meta']['model_id']
        records = []
        for item in selected:
            meta, turns = item['meta'], item['turns']
            key = condition(meta)
            unit = grid[key]
            identity = item['s0_identity']
            status, tags = infer_status(meta, turns)
            assistants = [t for t in turns if t['role'] == 'assistant']
            base = dict(episode_id=meta['episode_id'], model=model, cohort='api', group='api_reference',
                        source_batch=batch_id, batch_label=label, api_batch=phase, inference_stage='api',
                        unit=batch_id + ':' + unit['id'] + ':' + identity[:16],
                        dim=meta['dimension'], n=meta['n_objects'], lang=meta['language'],
                        condition=meta['initial_condition'], rep=key[-1], branch=meta['branch'],
                        order=meta.get('query_order'), replay=replay, replay_label='Client replay' if replay == 'api' else 'Preserved thinking on' if replay else 'Preserved thinking off (historical default)',
                        text_cot=any(t.get('thinking') for t in assistants), status=status,
                        generation_tags=tags, temperature=meta['temperature'], seed=meta.get('seed'),
                        thinking_budget=meta.get('thinking_budget'), provider=meta['provider'],
                        source_path=str(item['path'].relative_to(REPO)),
                        client_replay='Prior thinking returned when present; signatures retained for Opus.',
                        replay_evidence='Historical client source and run records; outgoing HTTP bodies not saved.',
                        backend_thinking_retention='Opus router unverified' if replay == 'api' else 'enabled in historical request code' if replay else 'disabled by documented standard endpoint default',
                        replay_evidence_file='history_evidence.json',
                        thinking_clear_setting=False if replay is True else 'omitted (default true)' if replay is False else None,
                        reference_object_match=meta['objects'] == unit['objects'],
                        init_prompt_matches_after_renaming=normalized_prompt(turns[0]['content'], meta['objects']) ==
                            normalized_prompt(unit['initial_prompt'], unit['objects']),
                        init_prompt_matches_after_wording_fix=normalized_prompt(turns[0]['content'], meta['objects']).replace('仅回复三个字：', '仅回复：').replace('“准备好了”三个字结尾', '“准备好了”结尾') ==
                            normalized_prompt(unit['initial_prompt'], unit['objects']),
                        s0_group_mismatch=key in mixed,
                        cot_leak=None, cot_revision=None)
            record = {**base, **analyze(meta, turns, status)}
            # Include the original user text in S0 identity, not just its answer.
            record['s0_hash'] = identity
            relative = Path('api_reference_20260911/transcripts') / batch_id / (meta['episode_id'] + '.html')
            dest = RUN / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(transcript_html(meta, turns, status).replace('../../dashboard.html', '../../../dashboard.html'))
            record['transcript'] = str(relative)
            records.append(record)
        present = {(condition(item['meta']), slot(item['meta'])) for item in selected}
        assert len(present) == len(selected), (batch_id, 'duplicate selected branch slots')
        for key, unit in grid.items():
            if key[-1] >= repetitions:
                continue
            for branch in unit['branches']:
                if (key, (branch['branch'], branch['query_order'])) in present:
                    continue
                records.append(dict(episode_id=batch_id + ':' + unit['id'] + ':' + branch['name'] + ':not_collected',
                                    model=model, cohort='api', group='api_reference', source_batch=batch_id,
                                    batch_label=label, api_batch=phase, inference_stage='api', replay=replay, temperature=loaded[0]['meta']['temperature'],
                                    unit=batch_id + ':' + unit['id'], dim=key[0], n=key[1], lang=key[2],
                                    condition=key[3], rep=key[4], branch=branch['branch'], order=branch['query_order'],
                                    status='not_collected', graph_valid=False, text_cot=True,
                                    consistent=None, cot_leak=None, cot_revision=None))
        enrich(records)
        all_records.extend({k: v for k, v in r.items() if k != 'edges'} for r in records)
        models.append(dict(id=model, group='api_reference', cohort='api', source_batch=batch_id,
                           target=360 * repetitions, text_cot=True))
        api_assistants = [t for r in selected for t in r['turns'] if t['role'] == 'assistant']
        audit[batch_id] = dict(source=root, label=label, directories=len(loaded), selected=len(selected),
                              excluded_restarts=len(surplus), duplicate_branch_slots=duplicate_slots,
                              observed_condition_cells=len(cells), s0_mixed_cells=mixed,
                              target=360 * repetitions, status_counts=dict(Counter(r['status'] for r in records)),
                              temperatures=dict(Counter(str(r['meta']['temperature']) for r in loaded)),
                              assistant_turns=len(api_assistants),
                              s0_with_thinking=sum(bool(next(t for t in r['turns'] if t['role']=='assistant').get('thinking')) for r in selected),
                              assistant_turns_with_thinking=sum(bool(t.get('thinking')) for t in api_assistants),
                              exact_object_matches=sum(r.get('reference_object_match', False) for r in records),
                              normalized_init_matches=sum(r.get('init_prompt_matches_after_renaming', False) for r in records),
                              init_matches_after_wording_fix=sum(r.get('init_prompt_matches_after_wording_fix', False) for r in records),
                              first_response_at=min(r['s0_timestamp'] for r in loaded),
                              last_response_at=max(t.get('timestamp', 0) for r in loaded for t in r['turns']),
                              selected_ids=[r['meta']['episode_id'] for r in selected],
                              excluded_ids=[r['meta']['episode_id'] for r in surplus])
        extras.extend(dict(source_batch=batch_id, source_path=str(r['path'].relative_to(REPO)),
                           episode_id=r['meta']['episode_id'], s0_identity=r['s0_identity'],
                           reason='older S0 or duplicate slot; retained in raw archive') for r in surplus)
    write(HERE / 'data.json', dict(models=models, records=all_records,
                                 imported_at=datetime.now(timezone.utc).isoformat(), audit=audit))
    write(HERE / 'audit.json', dict(batches=audit, additional_runs=extras, source_file_sha256=file_hashes,
                                  selection_rule='GLM Sep 2 split by recorded launch time and S0 timestamp; retain all 628 runs.'))
    print(json.dumps({k: {f: v for f, v in a.items() if f not in ['selected_ids', 'excluded_ids', 's0_mixed_cells']}
                      for k, a in audit.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
