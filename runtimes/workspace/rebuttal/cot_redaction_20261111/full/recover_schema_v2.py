"""Bounded schema recovery using saved annotations; never rerun the editor."""
from pathlib import Path
import fcntl
import hashlib
import io
import json
import subprocess
import sys
import time
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import apply_annotations, write
import semantic_full as semantic


def normalize(job, annotation):
    expected = {s['id'] for s in job['segments']}
    decisions = {}
    fixes = []
    for original in annotation['segments']:
        d = json.loads(json.dumps(original))
        if d['id'] not in expected:
            raise ValueError('Unknown segment ID; no automatic semantic guess')
        if d['id'] in decisions:
            if d != decisions[d['id']]:
                raise ValueError('Conflicting duplicate decisions; no automatic resolution')
            fixes.append(dict(kind='remove_identical_duplicate', id=d['id']))
            continue
        decisions[d['id']] = d
    if decisions.keys() != expected:
        raise ValueError('Missing segment IDs require fresh annotation, not imputation')
    for d in decisions.values():
        invalid = []
        for fact in d.get('relations', []):
            axis, a, b = fact.get('axis'), fact.get('before'), fact.get('after')
            if axis not in ('x', 'y')[:job['dimension']] or a not in job['objects'] or b not in job['objects'] or a == b:
                invalid.append(fact)
        if invalid:
            # Do not turn a typo into an invented fact; apply the existing conservative ambiguity policy.
            fixes.append(dict(kind='unresolvable_relation_mark_ambiguous', id=d['id'], invalid=invalid,
                              previous_decision=json.loads(json.dumps(d))))
            d.update(kind='ambiguous', relations=[], reason='Invalid normalized object/axis; conservative deletion pending independent audit.')
    if not fixes:
        raise ValueError('No supported deterministic schema repair')
    return {'segments': list(decisions.values())}, fixes


def recover(jid):
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    raw_annotation = json.loads((HERE / 'semantic_responses/editor' / (jid + '.json')).read_text())['parsed']
    annotation, fixes = normalize(job, raw_annotation)
    write(HERE / 'schema_normalization' / (jid + '.json'), dict(annotation=annotation, fixes=fixes,
          source_editor_response_sha256=hashlib.sha256((HERE / 'semantic_responses/editor' / (jid + '.json')).read_bytes()).hexdigest()))
    cleaned = apply_annotations(job, annotation)
    data = semantic.context(job)
    checker = (HERE / 'checker_prompt.txt').read_text()
    def verify(stage, value):
        content = dict(data, cleaned_cots=[dict(turn=i, text=t.get('thinking')) for i, t in enumerate(value['turns']) if t['role'] == 'assistant'])
        verdict = semantic.call(jid, stage, checker, content)
        return verdict, semantic.validate_check(verdict, job)
    verdict, passed = verify('schema_checker', cleaned)
    write(HERE / 'schema_initial_edits' / (jid + '.json'), dict(cleaned, semantic_check=verdict))
    if not passed and (verdict['missed_ids'] or verdict['overdeleted_ids']):
        cleaned = semantic.repair_once(job, cleaned, verdict)
        verdict, passed = verify('schema_rechecker', cleaned)
    cleaned.update(id=jid, model=job['model'], status='passed' if passed else 'audit_failed', semantic_check=verdict,
                   schema_recovery_applied=True, normalization_fixes=fixes, semantic_model='mimo-v2.6-pro',
                   temperature='provider_default_omitted', output_length='provider_default_omitted')
    original_path = HERE / 'cleaned' / (jid + '.json')
    previous = json.loads(original_path.read_text())
    assert previous['status'] == 'annotation_error'
    write(HERE / 'pre_schema_repair' / (jid + '.json'), previous)
    write(original_path, cleaned)
    if passed:
        # Main worker may have already skipped the rejected context. Schedule a cache-preserving recovery after it exits.
        write(HERE / 'recovery_requests' / (job['model'] + '.json'), dict(model=job['model'], reason='Schema repair passed independent check', at=time.time()))
    # The original collector transfers each filename once; explicitly transmit the versioned repair.
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        archive.add(original_path, arcname='cleaned/' + original_path.name)
        request = HERE / 'recovery_requests' / (job['model'] + '.json')
        if passed:
            archive.add(request, arcname='recovery_requests/' + request.name)
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o',
           'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'), '-p', '30600', 'root@127.0.0.1']
    subprocess.run(ssh + ['tar -xzf - -C /workspace/2026iclr_private_consistency/cot_redaction_20261111/full'],
                   input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
    return cleaned['status']


def main():
    lock = (HERE / 'schema_recovery_v2.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempted = set()
    ledger = HERE / 'SCHEMA_RECOVERY.json'
    if ledger.exists():
        attempted.update(json.loads(ledger.read_text()).get('rows', {}))
    rows = json.loads(ledger.read_text()).get('rows', {}) if ledger.exists() else {}
    deadline = time.monotonic() + 9 * 3600
    while time.monotonic() < deadline:
        for p in sorted((HERE / 'cleaned').glob('*.json')):
            x = json.loads(p.read_text())
            if x['status'] != 'annotation_error' or p.stem in attempted:
                continue
            attempted.add(p.stem)
            try:
                status = recover(p.stem)
                rows[p.stem] = dict(status=status, at=time.time())
            except Exception as exc:
                rows[p.stem] = dict(status='unrecovered', error=repr(exc), at=time.time())
            write(ledger, dict(phase='running', rows=rows, at=time.time()))
            print(p.stem, rows[p.stem], flush=True)
        statepath = HERE / 'SEMANTIC_STATUS.json'
        global_state = HERE / 'SEMANTIC_GLOBAL_STATUS.json'
        if global_state.exists() and json.loads(global_state.read_text())['phase'] in ('completed','api_stopped'):
            break
        time.sleep(45)
    write(ledger, dict(phase='settled', rows=rows, at=time.time()))


if __name__ == '__main__':
    main()
