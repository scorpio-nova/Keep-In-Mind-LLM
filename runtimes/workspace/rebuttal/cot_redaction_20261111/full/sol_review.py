"""Record direct in-chat Sol decisions; deterministic renderer, not an LLM substitute."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'sol_review_20261112'
sys.path.insert(0, str(HERE))
from core import sha, write, apply_annotations


def freeze():
    assert not (ROOT / 'PLAN.json').exists(), 'Already frozen, never reset Sol queue'
    ROOT.mkdir(exist_ok=True)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    tasks = []
    for row in manifest['inputs']:
        p = HERE / 'cleaned' / (row['id'] + '.json')
        current = json.loads(p.read_text())
        if current['status'] not in ['annotation_error', 'audit_failed']:
            continue
        job = json.loads((HERE / 'inputs' / p.name).read_text())
        assert job['closure']['status'] == 'ok'
        write(ROOT / 'baseline/cleaned' / p.name, current)
        tasks.append(dict(row, parent_status=current['status'], segments=len(job['segments']),
                          thinking_characters=sum(len(t.get('thinking') or '') for t in job['turns']),
                          parent_cleaned_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    tasks.sort(key=lambda r: (r['parent_status'] != 'annotation_error', r['thinking_characters'], r['id']))
    assert len(tasks) == 169
    plan = dict(version='sol-direct-edit-self-review-v1', at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                authorization='Human asked Sol to read traj, edit and review instead of timed-out MiMo; accepted in chat',
                tasks=tasks, total=len(tasks), source_counts=dict(Counter(r['parent_status'] for r in tasks)),
                source_manifest_sha256=hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest(),
                editor='Current chat Sol assistant, direct semantic reading',
                reviewer='Same assistant self-review, not independent or cross-model validation',
                primary_MiMo_files_untouched=True, no_new_external_API_calls=True,
                blind_input='Use only inputs/job: H, Q, past public responses, full past/current thinking, K. No current/future responses or reference files in semantic decisions.',
                prior_exposure='Assistant has previously seen aggregate results and invalid-answer examples; this is not a fresh zero-context blind independent audit.',
                edit_policy='Original closure/adoption rules; delete whole original lines only; no textual rewriting; public history unchanged.',
                acceptance='Deterministic invariants plus explicit same-assistant self-review, labelled separately. Not MiMo passed.',
                inference='Separate workspace/CLEAN caches, original BF16 checkpoint/template greedy seed2026 max2048 freshKV fullhistory; same FULL cache may be reused by exact job/source hash.',
                online_rollout=False,
                outcome_reporting='All169 selected failure contexts remain denominator, pending/rejected included; this conditional cohort cannot estimate full-population success.')
    write(ROOT / 'PLAN.json', plan)
    refresh()
    print(json.dumps({k: v for k, v in plan.items() if k != 'tasks'}, ensure_ascii=False, indent=2))


def refresh():
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    rows = {}
    for p in (ROOT / 'self_reviews').glob('*.json'):
        d = json.loads(p.read_text())
        rows[p.stem] = d['status']
    write(ROOT / 'STATUS.json', dict(phase='manual_review_in_progress', at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          total=plan['total'], reviewed=len(rows), pending=plan['total']-len(rows), rows=rows, counts=dict(Counter(rows.values())),
          independent_audit=False, new_MiMo_calls=0))


def record(jid, decisions, review):
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    row = next(r for r in plan['tasks'] if r['id'] == jid)
    assert not (ROOT / 'self_reviews' / (jid + '.json')).exists(), 'Review already frozen'
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    assert sha(job) == row['input_sha256']
    segments = {s['id']: s for s in job['segments']}
    assert set(decisions) == set(segments), 'Every segment needs explicit review coverage'
    annotation = dict(segments=[dict(id=s['id'], **decisions[s['id']]) for s in job['segments']])
    cleaned = apply_annotations(job, annotation)
    assert review['missed_ids'] == [] and review['overdeleted_ids'] == []
    assert review['current_or_future_response_consulted'] is False
    write(ROOT / 'annotations' / (jid + '.json'), dict(annotation, source_sha256=sha(job), editor=plan['editor']))
    # Artifact required by original inference code, status='passed' means this version's
    # explicit self-review acceptance only. It is never inserted into primary cleaned/.
    cleaned.update(id=jid, model=job['model'], status='passed', sol_status='self_review_accepted',
                   method_version=plan['version'], semantic_check=review,
                   independent_audit=False, same_assistant_self_review=True,
                   parent_status=row['parent_status'], no_MiMo_calls=True)
    write(ROOT / 'cleaned' / (jid + '.json'), cleaned)
    write(ROOT / 'self_reviews' / (jid + '.json'), dict(review, status='self_review_accepted',
          independent=False, at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          input_sha256=sha(job), annotation_sha256=sha(annotation), cleaned_sha256=sha(cleaned)))
    refresh()
    return cleaned


def pairs(axis, order):
    return [dict(axis=axis, before=a, after=b) for i,a in enumerate(order) for b in order[i+1:]]


def subject_rank(axis, subject, order):
    i = order.index(subject)
    return [dict(axis=axis, before=o, after=subject) if j<i else dict(axis=axis, before=subject, after=o)
            for j,o in enumerate(order) if j != i]


if __name__ == '__main__':
    {'freeze': freeze, 'refresh': refresh}[sys.argv[1]]()
