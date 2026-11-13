"""One targeted annotation recovery for omitted IDs, with independent whole-text audit."""
from pathlib import Path
import io
import json
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import semantic_full as semantic
from core import apply_annotations, write


def recover_id(jid):
    ledger = HERE / 'missing_segment_recovery' / (jid + '.json')
    if ledger.exists():
        raise RuntimeError('Targeted repair already attempted; inspect original evidence')
    write(ledger, dict(phase='started', id=jid, at=time.time(), bound='One targeted editor stage, one checker and at most one rechecker; each at most two recorded transport attempts'))
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    saved = json.loads((HERE / 'semantic_responses/editor' / (jid + '.json')).read_text())['parsed']
    expected = {s['id'] for s in job['segments']}
    present = {d['id'] for d in saved['segments']}
    if not present < expected:
        raise ValueError('Only missing-ID recovery supported')
    missing = expected - present
    data = semantic.context(job)
    data['segments'] = [s for s in job['segments'] if s['id'] in missing]
    data['context_cots'] = [dict(turn=i, text=t.get('thinking')) for i, t in enumerate(job['turns']) if t['role'] == 'assistant']
    prompt = (HERE / 'editor_prompt.txt').read_text() + '\nTargeted coverage repair: annotate ONLY the segments listed in segments. context_cots supplies the unchanged full prefix as context only. Return exactly these missing segment IDs; do not re-annotate other lines. No final/future response is supplied.\n'
    patch = semantic.call(jid, 'missing_segments_editor', prompt, data)
    if len(patch['segments']) != len(missing) or {d['id'] for d in patch['segments']} != missing:
        raise ValueError('Targeted response still has invalid coverage')
    annotation = dict(segments=saved['segments'] + patch['segments'])
    cleaned = apply_annotations(job, annotation)
    checker = (HERE / 'checker_prompt.txt').read_text()
    full_data = semantic.context(job)
    def check(stage, edited):
        payload = dict(full_data, cleaned_cots=[dict(turn=i, text=t.get('thinking')) for i, t in enumerate(edited['turns']) if t['role'] == 'assistant'])
        verdict = semantic.call(jid, stage, checker, payload)
        return verdict, semantic.validate_check(verdict, job)
    verdict, passed = check('missing_segments_checker', cleaned)
    write(HERE / 'missing_segment_initial_edits' / (jid + '.json'), dict(cleaned, semantic_check=verdict))
    if not passed and (verdict['missed_ids'] or verdict['overdeleted_ids']):
        cleaned = semantic.repair_once(job, cleaned, verdict)
        verdict, passed = check('missing_segments_rechecker', cleaned)
    cleaned.update(id=jid, model=job['model'], status='passed' if passed else 'audit_failed', semantic_check=verdict,
                   missing_segment_recovery=True, missing_ids=sorted(missing),
                   temperature='provider_default_omitted', output_length='provider_default_omitted')
    target = HERE / 'cleaned' / (jid + '.json')
    prior = json.loads(target.read_text())
    assert prior['status'] == 'annotation_error'
    write(HERE / 'pre_missing_segment_repair' / target.name, prior)
    write(target, cleaned)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        archive.add(target, arcname='cleaned/' + target.name)
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'),
           '-p', '30600', 'root@127.0.0.1', 'tar -xzf - -C /workspace/2026iclr_private_consistency/cot_redaction_20261111/full']
    subprocess.run(ssh, input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
    write(ledger, dict(phase='settled', id=jid, status=cleaned['status'], missing_ids=sorted(missing), at=time.time(),
          note='Qwen27 originally skipped this context; after current resident worker ends, schedule cache-preserving missing-CLEAN recovery on its single GPU.'))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('jid')
    args = p.parse_args()
    try:
        recover_id(args.jid)
    except Exception as exc:
        path = HERE / 'missing_segment_recovery' / (args.jid + '.json')
        value = json.loads(path.read_text()) if path.exists() else {}
        write(path, dict(value, phase='failed', error=repr(exc), at=time.time()))
        raise
