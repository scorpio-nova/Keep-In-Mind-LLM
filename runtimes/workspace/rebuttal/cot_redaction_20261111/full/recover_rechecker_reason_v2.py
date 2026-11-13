"""Recover malformed final justification without another semantic edit cycle."""
from pathlib import Path
import io
import json
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import semantic_global_v2 as semantic
from core import apply_annotations, write


def main():
    jid = sys.argv[1]
    ledger = HERE / 'rechecker_reason_recovery' / (sys.argv[1] + '.json')
    assert not ledger.exists(), 'Recovery already attempted; inspect evidence'
    write(ledger, dict(phase='started', id=jid, at=time.time(), no_further_edit_cycle=True))
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    annotation = json.loads((HERE / 'semantic_responses/editor' / (jid + '.json')).read_text())['parsed']
    initial_check = json.loads((HERE / 'semantic_responses/checker' / (jid + '.json')).read_text())['parsed']
    semantic.validate_check(initial_check, job)
    original = apply_annotations(job, annotation)
    corrected = semantic.repair_once(job, original, initial_check)
    raw_path = HERE / 'requests/rechecker' / jid / '2_response.json'
    raw = json.loads(raw_path.read_text())
    assert raw['stop_reason'] == 'end_turn'
    text = '\n'.join(b.get('text', '') for b in raw['content'] if b['type'] == 'text')
    prefix, marker, reason = text.partition('"reason":')
    assert marker and prefix.rstrip().endswith(',')
    parsed = json.loads(prefix + '"reason":"Original final explanation preserved as raw text; malformed suffix only."}')
    assert set(parsed) == {'passed', 'missed_ids', 'overdeleted_ids', 'ambiguous_ids', 'candidate_cues_remain', 'reason'}
    assert semantic.validate_check(parsed, job), 'Recovered decision is not a semantic pass'
    write(HERE / 'rechecker_reason_sources' / (jid + '.json'), dict(id=jid, source=str(raw_path.relative_to(HERE)), verdict=parsed, raw_reason=reason))
    data = semantic.context(job)
    data['cleaned_cots'] = [dict(turn=i, text=t.get('thinking')) for i, t in enumerate(corrected['turns']) if t['role'] == 'assistant']
    # Independent confirmation of the same text; no further correction even on a negative verdict.
    verdict = semantic.call(jid, 'rechecker_reason_confirmation', (HERE / 'checker_prompt.txt').read_text(), data)
    passed = semantic.validate_check(verdict, job)
    corrected.update(id=jid, model=job['model'], status='passed' if passed else 'audit_failed',
                     semantic_check=verdict, rechecker_reason_syntax_recovery=True,
                     temperature='provider_default_omitted', output_length='provider_default_omitted')
    target = HERE / 'cleaned' / (jid + '.json')
    prior = json.loads(target.read_text())
    assert prior['status'] == 'annotation_error'
    write(HERE / 'pre_rechecker_reason_repair' / target.name, prior)
    write(target, corrected)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        archive.add(target, arcname='cleaned/' + target.name)
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'),
           '-p', '30600', 'root@127.0.0.1', 'tar -xzf - -C /workspace/2026iclr_private_consistency/cot_redaction_20261111/full']
    subprocess.run(ssh, input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
    write(ledger, dict(phase='settled', id=jid, status=corrected['status'], at=time.time(), no_further_edit_cycle=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        path = HERE / 'rechecker_reason_recovery' / (sys.argv[1] + '.json')
        value = json.loads(path.read_text()) if path.exists() else {}
        write(path, dict(value, phase='failed', error=repr(exc), at=time.time()))
        raise
