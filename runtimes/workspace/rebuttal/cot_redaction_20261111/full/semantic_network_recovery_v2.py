"""Versioned transport recovery with persistent attempts, shared pacing and circuit breaker."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
REC = HERE / 'network_recovery_20261112'
sys.path.insert(0, str(HERE))
from core import apply_annotations, write, sha
from semantic_full import secret, context, validate_check, repair_once

MUTEX = threading.RLock()
STOP = threading.Event()
ROWS = {}
PLAN = None


class CircuitOpen(RuntimeError):
    pass


class UnknownAttempt(RuntimeError):
    pass


def trip(jid, stage, error):
    with MUTEX:
        STOP.set()
        if not (REC / 'CIRCUIT.json').exists():
            write(REC / 'CIRCUIT.json', dict(at=time.time(), id=jid, stage=stage,
                  error=repr(error), phase='open', action='No additional requests; save in-flight results'))


def reserve(jid, stage, reqpath, body, fingerprint):
    with (HERE / 'global_api_pacing.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = HERE / 'global_last_api_start.json'
        previous = json.loads(stamp.read_text())['at'] if stamp.exists() else 0
        delay = max(0, 2.1 - (time.time() - previous))
        if delay:
            time.sleep(delay)
        with MUTEX:
            if STOP.is_set() or (REC / 'CIRCUIT.json').exists():
                raise CircuitOpen('Circuit is open; no new request')
            reqpath.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive create is the durable point of ownership, before networking.
            with reqpath.open('x') as out:
                json.dump(dict(request_sha256=fingerprint, body=body, at=time.time(),
                          pid=os.getpid(), recovery_version=PLAN['version']), out, ensure_ascii=False, indent=2)
                out.flush()
                os.fsync(out.fileno())
            write(stamp, dict(at=time.time(), job=jid, stage=stage, recovery=PLAN['version']))


def call(jid, stage, system, data):
    body = dict(model='mimo-v2.6-pro', system=system,
                messages=[dict(role='user', content=json.dumps(data, ensure_ascii=False))])
    assert not {'temperature', 'max_tokens', 'max_output_tokens', 'max_completion_tokens'} & body.keys()
    fingerprint = sha(body)
    saved = REC / 'semantic_responses' / stage / (jid + '.json')
    for cached in [saved, HERE / 'semantic_responses' / stage / (jid + '.json')]:
        if cached.exists():
            result = json.loads(cached.read_text())
            assert result['request_sha256'] == fingerprint, 'Cached stage input changed'
            return result['parsed']
    # Recovery starts from a proven transport failure or an originally uncalled downstream stage.
    prior = HERE / 'requests' / stage / jid
    old = list(prior.glob('[12].json'))
    if old:
        for req in old:
            err = req.with_name(req.stem + '_error.json')
            assert err.exists() and any(k in err.read_text() for k in
                ['SSLEOFError', 'IncompleteRead', 'ConnectTimeout', 'TimeoutError', 'timed out']), 'Refuse non-transport retry'
            assert json.loads(req.read_text())['request_sha256'] == fingerprint, 'Recovery changed stage input'
    for attempt in range(1, 3):
        reqpath = REC / 'requests' / stage / jid / (str(attempt) + '.json')
        if reqpath.exists():
            assert json.loads(reqpath.read_text())['request_sha256'] == fingerprint
            response_path = reqpath.with_name(f'{attempt}_response.json')
            if response_path.exists() and not reqpath.with_name(f'{attempt}_error.json').exists():
                raw = json.loads(response_path.read_text())
                if raw.get('stop_reason') == 'end_turn':
                    text = '\n'.join(b.get('text', '') for b in raw['content'] if b['type'] == 'text').strip()
                    if text.startswith('```'):
                        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
                    parsed = json.loads(text)
                    write(saved, dict(request_sha256=fingerprint, parsed=parsed, raw=raw,
                                      recovered_saved_response=True, recovery_version=PLAN['version']))
                    return parsed
            if not reqpath.with_name(f'{attempt}_error.json').exists() and not reqpath.with_name(f'{attempt}_response.json').exists():
                raise UnknownAttempt(f'Unresolved durable request {reqpath}; do not send again')
            continue
        reserve(jid, stage, reqpath, body, fingerprint)
        request = urllib.request.Request('https://api.xiaomimimo.com/anthropic/v1/messages',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + secret(),
            'anthropic-version': '2023-06-01', 'Content-Type': 'application/json'})
        started = time.monotonic()
        transport_complete = False
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                wire = response.read()
            transport_complete = True
            # Raw bytes are preserved even if the API envelope or answer JSON is malformed.
            rawpath = reqpath.with_name(f'{attempt}_wire.txt')
            rawpath.write_bytes(wire)
            raw = json.loads(wire)
            write(reqpath.with_name(f'{attempt}_response.json'), raw)
            if raw.get('stop_reason') != 'end_turn':
                raise ValueError('Incomplete API response: ' + str(raw.get('stop_reason')))
            text = '\n'.join(b.get('text', '') for b in raw['content'] if b['type'] == 'text').strip()
            if text.startswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0]
            parsed = json.loads(text)
            write(saved, dict(request_sha256=fingerprint, parsed=parsed, raw=raw,
                              elapsed_seconds=time.monotonic() - started, recovery_version=PLAN['version']))
            return parsed
        except Exception as exc:
            error = dict(error=repr(exc), at=time.time(), elapsed_seconds=time.monotonic() - started,
                         transport_complete=transport_complete)
            partial = getattr(exc, 'partial', None)
            if partial is None:
                partial = getattr(getattr(exc, 'reason', None), 'partial', None)
            if isinstance(partial, bytes):
                reqpath.with_name(f'{attempt}_partial_wire.txt').write_bytes(partial)
                error['partial_bytes_saved'] = len(partial)
            if isinstance(exc, urllib.error.HTTPError):
                error['http_status'] = exc.code
                try:
                    error['text'] = exc.read().decode(errors='replace')
                except Exception as body_error:
                    error['error_body_read_failure'] = repr(body_error)
            write(reqpath.with_name(f'{attempt}_error.json'), error)
            if not transport_complete or isinstance(exc, urllib.error.HTTPError):
                trip(jid, stage, exc)
                raise CircuitOpen('Transport/HTTP failure opened circuit') from exc
            time.sleep(2)
    raise RuntimeError('Recovery bounded stage attempts exhausted')


def execute(row, editor, checker):
    jid = row['id']
    final = REC / 'cleaned' / (jid + '.json')
    if final.exists():
        value = json.loads(final.read_text())
        canonical = HERE / 'cleaned' / (jid + '.json')
        prior = json.loads(canonical.read_text())
        if prior.get('recovery_version') != PLAN['version']:
            assert prior == json.loads((REC / 'baseline/cleaned' / (jid + '.json')).read_text())
            write(canonical, value)
        else:
            assert prior == value
        return value['status']
    with (REC / 'job_locks' / (jid + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
        assert sha(job) == row['input_sha256'] and job['closure']['status'] == 'ok'
        data = context(job)
        annotation = call(jid, 'editor', editor, data)
        cleaned = apply_annotations(job, annotation)

        def verify(stage, value):
            payload = dict(data, cleaned_cots=[dict(turn=i, text=t.get('thinking'))
                           for i, t in enumerate(value['turns']) if t['role'] == 'assistant'])
            verdict = call(jid, stage, checker, payload)
            return verdict, validate_check(verdict, job)

        if row['resume_stage'] == 'rechecker_reason_confirmation':
            initial_check = json.loads((HERE / 'semantic_responses/checker' / (jid + '.json')).read_text())['parsed']
            validate_check(initial_check, job)
            cleaned = repair_once(job, cleaned, initial_check)
            verdict, passed = verify('rechecker_reason_confirmation', cleaned)
            cleaned['rechecker_reason_syntax_recovery'] = True
        else:
            verdict, passed = verify('checker', cleaned)
            write(REC / 'initial_edits' / (jid + '.json'), dict(cleaned, semantic_check=verdict,
                  status='passed' if passed else 'audit_failed'))
            if not passed and (verdict['missed_ids'] or verdict['overdeleted_ids']):
                cleaned = repair_once(job, cleaned, verdict)
                verdict, passed = verify('rechecker', cleaned)
        cleaned.update(id=jid, model=job['model'], semantic_check=verdict,
                       status='passed' if passed else 'audit_failed', semantic_model='mimo-v2.6-pro',
                       temperature='provider_default_omitted', output_length='provider_default_omitted',
                       recovery_version=PLAN['version'], original_status='annotation_error',
                       recovery_evidence=str(final.relative_to(HERE)))
        write(final, cleaned)
        # Frozen baseline retains the original error. Canonical file is the explicitly versioned overlay.
        assert sha(json.loads((REC / 'baseline/cleaned' / (jid + '.json')).read_text())) == sha(
            json.loads((HERE / 'cleaned' / (jid + '.json')).read_text())), 'Unexpected concurrent canonical mutation'
        write(HERE / 'cleaned' / (jid + '.json'), cleaned)
        return cleaned['status']


def status(phase):
    with MUTEX:
        write(REC / 'STATUS.json', dict(phase=phase, pid=os.getpid(), at=time.time(),
              total=len(PLAN['tasks']), completed=len(ROWS), rows=dict(ROWS), counts=dict(Counter(ROWS.values())),
              recovery_version=PLAN['version'], implementation_version='network-resume-v2-four-workers', circuit_open=(REC / 'CIRCUIT.json').exists()))


def wrapped(row, editor, checker):
    jid = row['id']
    if STOP.is_set() or (REC / 'CIRCUIT.json').exists():
        return 'blocked_by_circuit'
    try:
        return execute(row, editor, checker)
    except CircuitOpen:
        return 'blocked_by_circuit'
    except UnknownAttempt as exc:
        trip(jid, 'unknown', exc)
        return 'unknown_attempt_needs_review'
    except Exception as exc:
        write(REC / 'errors' / (jid + '.json'), dict(id=jid, status='annotation_error', error=repr(exc), at=time.time()))
        return 'annotation_error'


def main():
    global PLAN
    PLAN = json.loads((REC / 'PLAN.json').read_text())
    locks = []
    for name in ['semantic.lock', 'semantic_global.lock', 'semantic_recovery.lock']:
        lock = (HERE / name).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    (REC / 'job_locks').mkdir(exist_ok=True)
    assert not (REC / 'CIRCUIT.json').exists(), 'Circuit requires evidence review before resuming'
    assert hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest() == PLAN['original_manifest_sha256']
    manifest = json.loads((HERE / 'manifest.json').read_text())
    editor = (HERE / 'editor_prompt.txt').read_text()
    checker = (HERE / 'checker_prompt.txt').read_text()
    assert hashlib.sha256(editor.encode()).hexdigest() == manifest['editor']['prompt_sha256']
    assert hashlib.sha256(checker.encode()).hexdigest() == manifest['checker']['prompt_sha256']
    tasks = []
    for row in sorted(PLAN['tasks'], key=lambda r: (r['segments'], r['id'])):
        final = REC / 'cleaned' / (row['id'] + '.json')
        error = REC / 'errors' / (row['id'] + '.json')
        if final.exists():
            ROWS[row['id']] = json.loads(final.read_text())['status']
        elif error.exists():
            ROWS[row['id']] = 'annotation_error'
        else:
            tasks.append(row)
    if not tasks:
        status('completed')
        return
    # A real unfinished context is the canary, not a previously completed cached job.
    canary = tasks.pop(0)
    status('canary')
    ROWS[canary['id']] = wrapped(canary, editor, checker)
    status('running' if not STOP.is_set() else 'circuit_draining')
    if not STOP.is_set() and ROWS[canary['id']] in ('passed', 'audit_failed'):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(wrapped, row, editor, checker): row for row in tasks}
            for future in as_completed(futures):
                row = futures[future]
                ROWS[row['id']] = future.result()
                status('circuit_draining' if STOP.is_set() else 'running')
                print(row['id'], ROWS[row['id']], flush=True)
    status('api_stopped' if STOP.is_set() else 'completed' if len(ROWS) == len(PLAN['tasks']) else 'canary_failed')


if __name__ == '__main__':
    main()
