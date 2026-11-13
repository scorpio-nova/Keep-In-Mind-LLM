"""Recover complete verdict fields when only the free-text reason has invalid JSON."""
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


def recover(jid):
    ledger = HERE / 'verdict_syntax_recovery' / (jid + '.json')
    if ledger.exists():
        return
    write(ledger, dict(phase='started', at=time.time()))
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    # Deterministic selection: latest recorded attempt in the initial checker stage.
    paths = sorted((HERE / 'requests/checker' / jid).glob('[12]_response.json'))
    if not paths:
        raise ValueError('No saved complete initial checker response')
    path = paths[-1]
    raw = json.loads(path.read_text())
    if raw.get('stop_reason') != 'end_turn':
        raise ValueError('Incomplete response cannot be syntax-recovered')
    text = '\n'.join(b.get('text', '') for b in raw['content'] if b['type'] == 'text').strip()
    prefix, marker, reason = text.partition('"reason":')
    if not marker or not prefix.rstrip().endswith(','):
        raise ValueError('No isolated final reason field')
    check = json.loads(prefix + '"reason":""}')
    expected = {'passed', 'missed_ids', 'overdeleted_ids', 'candidate_cues_remain', 'ambiguous_ids', 'reason'}
    if set(check) != expected or type(check['candidate_cues_remain']) is not bool:
        raise ValueError('Incomplete verdict fields; cannot recover')
    semantic.validate_check(check, job)
    check['reason'] = 'Original justification kept verbatim in syntax recovery record; no verdict field inferred.'
    write(HERE / 'syntax_recovered_checks' / (jid + '.json'), dict(verdict=check, source=str(path.relative_to(HERE)), raw_reason=reason,
          method='Parse unchanged complete structured prefix; isolate only malformed free-text justification.'))
    annotation = json.loads((HERE / 'semantic_responses/editor' / (jid + '.json')).read_text())['parsed']
    cleaned = apply_annotations(job, annotation)
    # This is the initial verdict, so at most one original-policy edit correction is permitted.
    if not check['passed'] and (check['missed_ids'] or check['overdeleted_ids']):
        cleaned = semantic.repair_once(job, cleaned, check)
    payload = semantic.context(job)
    payload['cleaned_cots'] = [dict(turn=i, text=t.get('thinking')) for i, t in enumerate(cleaned['turns']) if t['role'] == 'assistant']
    verdict = semantic.call(jid, 'syntax_recovery_independent_check', (HERE / 'checker_prompt.txt').read_text(), payload)
    passed = semantic.validate_check(verdict, job)
    cleaned.update(id=jid, model=job['model'], status='passed' if passed else 'audit_failed', semantic_check=verdict,
                   syntax_recovery=True, temperature='provider_default_omitted', output_length='provider_default_omitted')
    target = HERE / 'cleaned' / (jid + '.json')
    prior = json.loads(target.read_text())
    assert prior['status'] == 'annotation_error'
    write(HERE / 'pre_verdict_syntax_repair' / target.name, prior)
    write(target, cleaned)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        archive.add(target, arcname='cleaned/' + target.name)
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'),
           '-p', '30600', 'root@127.0.0.1', 'tar -xzf - -C /workspace/2026iclr_private_consistency/cot_redaction_20261111/full']
    subprocess.run(ssh, input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
    write(ledger, dict(phase='settled', status=cleaned['status'], at=time.time(), source_checker=str(path)))


if __name__ == '__main__':
    for jid in ['qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_00__turn0',
                'nanbeige33__1d_n8_en_free_shared_objects__random_03__turn0']:
        try:
            recover(jid)
        except Exception as exc:
            write(HERE / 'verdict_syntax_recovery' / (jid + '.json'), dict(phase='failed', error=repr(exc), at=time.time()))
