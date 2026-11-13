"""Bounded saved-output format recovery after priority1 drains; no extra editor."""
from pathlib import Path
import fcntl
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
REC = HERE / 'network_recovery_20261112'
sys.path.insert(0, str(HERE))
from core import write, sha
from semantic_full import context, validate_check, repair_once
import semantic_network_recovery as api


def main():
    singleton = (REC / 'format_recovery.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    statepath = REC / 'FORMAT_STATUS.json'
    def state(phase, **kwargs):
        write(statepath, dict(phase=phase, pid=os.getpid(), at=time.time(), **kwargs))
    state('waiting_priority1_drain')
    while True:
        semantic = json.loads((REC / 'STATUS.json').read_text())
        driver = json.loads((REC / 'DRIVER_STATUS.json').read_text())
        if semantic['phase'] in ['api_stopped', 'canary_failed']:
            state('blocked_by_priority1', reason=semantic['phase'])
            return
        if semantic['phase'] == 'completed' and driver['phase'] == 'settled_recovery_needs_analysis':
            break
        time.sleep(30)
    locks = []
    for name in ['semantic.lock', 'semantic_global.lock', 'semantic_recovery.lock']:
        lock = (HERE / name).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    api.PLAN = json.loads((REC / 'PLAN.json').read_text())
    assert hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest() == api.PLAN['original_manifest_sha256']
    manifest = json.loads((HERE / 'manifest.json').read_text())
    checker = (HERE / 'checker_prompt.txt').read_text()
    assert hashlib.sha256(checker.encode()).hexdigest() == manifest['checker']['prompt_sha256']
    assert not (REC / 'CIRCUIT.json').exists()
    if not (REC / 'PRE_FORMAT_STATUS.json').exists():
        write(REC / 'PRE_FORMAT_STATUS.json', semantic)
    semantic.update(phase='format_recovery', format_recovery_pid=os.getpid())
    write(REC / 'STATUS.json', semantic)
    outcomes = {}
    paths = sorted((REC / 'schema_prepared').glob('*.json')) + sorted((REC / 'syntax_prepared').glob('*.json'))
    for path in paths:
        prepared = json.loads(path.read_text())
        jid = prepared['id']
        output = REC / 'format_results' / (jid + '.json')
        if output.exists():
            outcomes[jid] = json.loads(output.read_text())['status']
            continue
        if (REC / 'cleaned' / (jid + '.json')).exists():
            outcomes[jid] = 'already_terminal'
            continue
        job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
        value = prepared['candidate']
        assert value['source_sha256'] == sha(job)
        original_path = REC / 'semantic_responses/editor' / (jid + '.json') if path.parent.name == 'schema_prepared' else HERE / prepared['source']
        assert hashlib.sha256(original_path.read_bytes()).hexdigest() == prepared['source_sha256']
        def check(stage, candidate):
            payload = dict(context(job), cleaned_cots=[dict(turn=i, text=t.get('thinking'))
                           for i, t in enumerate(candidate['turns']) if t['role'] == 'assistant'])
            verdict = api.call(jid, stage, checker, payload)
            return verdict, validate_check(verdict, job)
        try:
            if path.parent.name == 'schema_prepared':
                verdict, passed = check('checker', value)
                if not passed and (verdict['missed_ids'] or verdict['overdeleted_ids']):
                    value = repair_once(job, value, verdict)
                    verdict, passed = check('rechecker', value)
            else:
                # Malformed reason only: one independent confirmation, no new edit loop.
                verdict, passed = check('syntax_recovery_independent_check', value)
            value.update(id=jid, model=job['model'], status='passed' if passed else 'audit_failed',
                         semantic_check=verdict, recovery_version=api.PLAN['version'],
                         format_recovery=dict(version='saved-output-format-v1', source=str(path.relative_to(HERE)), no_editor_call=True),
                         temperature='provider_default_omitted', output_length='provider_default_omitted')
            assert json.loads((HERE / 'cleaned' / (jid + '.json')).read_text())['status'] == 'annotation_error'
            write(output, value)
            write(REC / 'cleaned' / (jid + '.json'), value)
            write(HERE / 'cleaned' / (jid + '.json'), value)
            outcomes[jid] = value['status']
        except Exception as exc:
            write(REC / 'format_errors' / (jid + '.json'), dict(id=jid, error=repr(exc), at=time.time()))
            outcomes[jid] = 'blocked_by_circuit' if api.STOP.is_set() else 'annotation_error'
        state('running', outcomes=outcomes)
        if api.STOP.is_set():
            state('api_stopped', outcomes=outcomes)
            return
    semantic['rows'].update({k: v for k, v in outcomes.items() if v != 'already_terminal'})
    from collections import Counter
    semantic.update(phase='completed', counts=dict(Counter(semantic['rows'].values())),
                    format_recovery_outcomes=outcomes, format_recovery_at=time.time())
    write(REC / 'STATUS.json', semantic)
    # The original collector/queue already settled. Start a missing-only second collection pass.
    driver.update(phase='awaiting_format_generation', format_outcomes=outcomes, at=time.time())
    write(REC / 'DRIVER_STATUS.json', driver)
    remote = '/workspace/2026iclr_private_consistency/cot_redaction_20261111/full'
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o',
           'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'), '-p', '30854', 'root@127.0.0.1']
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        tar.add(REC / 'STATUS.json', arcname='network_recovery_20261112/STATUS.json')
        for jid, outcome in outcomes.items():
            if outcome in ['passed', 'audit_failed']:
                tar.add(HERE / 'cleaned' / (jid + '.json'), arcname='cleaned/' + jid + '.json')
    subprocess.run(ssh + ['tar -xzf - -C ' + remote], input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
    code = '''from pathlib import Path
import subprocess,json,time
r=Path(ROOT)
with (r/'logs/network-format-queue.log').open('a') as log:
 p=subprocess.Popen(['python3','-u',str(r/'recovery_gpu_queue.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(pid=p.pid,at=time.time(),reason='Post-format missing-only generation')))
'''.replace('ROOT', repr(remote))
    result = subprocess.run(ssh + ['python3 -c ' + shlex.quote(code)], capture_output=True, text=True, timeout=30, check=True)
    write(REC / 'GPU_LAUNCH_format.json', json.loads(result.stdout))
    with (REC / 'driver.log').open('a') as log:
        process = subprocess.Popen([sys.executable, '-u', str(HERE / 'driver_network_recovery.py')], cwd=HERE,
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    write(REC / 'DRIVER_LAUNCH_format.json', dict(pid=process.pid, at=time.time(), reason='Post-format missing-only collection'))
    reporter_record = REC / 'REPORT_LAUNCH.json'
    reporter = json.loads(reporter_record.read_text()) if reporter_record.exists() else {}
    command = subprocess.run(['ps', '-p', str(reporter.get('pid', -1)), '-o', 'args='], capture_output=True, text=True).stdout
    if 'report_recovery_watch.py' not in command:
        with (REC / 'report.log').open('a') as log:
            reporting = subprocess.Popen([sys.executable, '-u', str(HERE / 'report_recovery_watch.py')], cwd=HERE,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        write(REC / 'REPORT_LAUNCH_format.json', dict(pid=reporting.pid, at=time.time()))
    state('completed', outcomes=outcomes, continuation_collector_pid=process.pid)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write(REC / 'FORMAT_STATUS.json', dict(phase='engineering_error', pid=os.getpid(), at=time.time(), error=repr(exc)))
        raise
