"""Three bounded MiMo workers; provider-default sampling/output limits."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import fcntl
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import apply_annotations, write, sha

STOP = threading.Event()
PACE = threading.Lock()
LAST = [0.0]
STATE_LOCK = threading.Lock()
ROWS = {}


def secret():
    env = dict(os.environ)
    path = HERE.parents[2] / '.env'
    for line in path.read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k, v = line.split('=', 1)
            env.setdefault(k.strip(), v.strip().strip('"\''))
    return env['MIMO_API_KEY']


def call(jid, stage, system, data):
    body = dict(model='mimo-v2.6-pro', system=system,
                messages=[dict(role='user', content=json.dumps(data, ensure_ascii=False))])
    assert not {'temperature', 'max_tokens', 'max_output_tokens', 'max_completion_tokens'} & body.keys()
    fingerprint = sha(body)
    saved = HERE / 'semantic_responses' / stage / (jid + '.json')
    if saved.exists():
        result = json.loads(saved.read_text())
        assert result['request_sha256'] == fingerprint
        return result['parsed']
    for attempt in range(2):
        if STOP.is_set():
            raise RuntimeError('API batch stopped by permanent error')
        reqpath = HERE / 'requests' / stage / jid / (str(attempt + 1) + '.json')
        if reqpath.exists():
            continue
        # One shared pacing lock controls every call from this successor (all8threads).
        with (HERE / 'global_api_pacing.lock').open('a') as pacing_lock:
            fcntl.flock(pacing_lock, fcntl.LOCK_EX)
            stamp = HERE / 'global_last_api_start.json'
            previous = json.loads(stamp.read_text())['at'] if stamp.exists() else 0
            wait = max(0, 2.10 - (time.time() - previous))
            if wait:
                time.sleep(wait)
            write(stamp, dict(at=time.time(), job=jid, stage=stage))
        write(reqpath, dict(request_sha256=fingerprint, body=body, at=time.time()))
        req = urllib.request.Request('https://api.xiaomimimo.com/anthropic/v1/messages', data=json.dumps(body).encode(),
             headers={'Authorization': 'Bearer ' + secret(), 'anthropic-version': '2023-06-01', 'Content-Type': 'application/json'})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=900) as response:
                raw = json.loads(response.read())
            write(reqpath.with_name(f'{attempt + 1}_response.json'), raw)
            if raw.get('stop_reason') != 'end_turn':
                raise ValueError('Incomplete API response: ' + str(raw.get('stop_reason')))
            text = '\n'.join(b.get('text', '') for b in raw['content'] if b['type'] == 'text').strip()
            if text.startswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0]
            parsed = json.loads(text)
            write(saved, dict(request_sha256=fingerprint, parsed=parsed, raw=raw, elapsed_seconds=time.monotonic() - started))
            return parsed
        except urllib.error.HTTPError as exc:
            write(reqpath.with_name(f'{attempt + 1}_error.json'), dict(http_status=exc.code, text=exc.read().decode(errors='replace')))
            if exc.code in (400, 401, 402, 403, 404, 429):
                STOP.set()
                raise
        except Exception as exc:
            write(reqpath.with_name(f'{attempt + 1}_error.json'), dict(error=repr(exc)))
        time.sleep(2)
    raise RuntimeError('Bounded API attempts exhausted')


def context(job):
    return dict(objects=job['objects'], dimension=job['dimension'], K=job['closure'],
                user_messages=[dict(turn=i, text=t['content']) for i, t in enumerate(job['turns']) if t['role'] == 'user'],
                past_public_responses=[dict(turn=i, text=t['content']) for i, t in enumerate(job['turns'][:-1]) if t['role'] == 'assistant'],
                segments=job['segments'])


def validate_check(check, job):
    if type(check.get('passed')) is not bool:
        raise ValueError('Missing boolean verifier decision')
    ids = {s['id'] for s in job['segments']}
    for field in ('missed_ids', 'overdeleted_ids', 'ambiguous_ids'):
        values = check.get(field)
        if not isinstance(values, list) or not all(v in ids for v in values) or len(set(values)) != len(values):
            raise ValueError('Invalid verifier issue IDs: ' + field)
    return check['passed'] and not check['missed_ids'] and not check['overdeleted_ids']


def repair_once(job, cleaned, check):
    # Explicit bounded correction from independent checker, original rejected edit preserved.
    known = {s['id']: s for s in job['segments']}
    deletions = (set(cleaned['deleted_ids']) | set(check['missed_ids'])) - set(check['overdeleted_ids'])
    if set(check['missed_ids']) & set(check['overdeleted_ids']):
        raise ValueError('Checker simultaneously requests removal and restoration')
    turns = json.loads(json.dumps(job['turns']))
    for i, turn in enumerate(turns):
        if turn['role'] != 'assistant':
            continue
        original = turn.get('thinking') or ''
        cursor, parts = 0, []
        for span in sorted((known[k] for k in deletions if known[k]['turn'] == i), key=lambda s: s['start']):
            assert original[span['start']:span['end']] == span['text']
            parts.append(original[cursor:span['start']])
            cursor = span['end']
        parts.append(original[cursor:])
        turn['thinking'] = ''.join(parts) if turn.get('thinking') is not None else None
        assert turn['content'] == job['turns'][i]['content']
    return dict(cleaned, turns=turns, deleted_ids=sorted(deletions),
                edit_log=[known[k] for k in sorted(deletions)], repair_applied=True,
                initial_checker=check, deleted_characters=sum(len(known[k]['text']) for k in deletions))


def execute(row, editor_prompt, checker_prompt):
    jid = row['id']
    output = HERE / 'cleaned' / (jid + '.json')
    if output.exists():
        cached = json.loads(output.read_text())
        if cached['status'] != 'delegated_to_global':
            return cached['status']
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    assert sha(job) == row['input_sha256']
    if job['closure']['status'] != 'ok':
        write(output, dict(status='conflicting_history', id=jid))
        return 'conflicting_history'
    data = context(job)
    annotated = call(jid, 'editor', editor_prompt, data)
    cleaned = apply_annotations(job, annotated)
    def verify(stage, value):
        check_input = dict(data, cleaned_cots=[dict(turn=i, text=t.get('thinking')) for i, t in enumerate(value['turns']) if t['role'] == 'assistant'])
        verdict = call(jid, stage, checker_prompt, check_input)
        return verdict, validate_check(verdict, job)
    verdict, passed = verify('checker', cleaned)
    write(HERE / 'initial_edits' / (jid + '.json'), dict(cleaned, semantic_check=verdict, status='passed' if passed else 'audit_failed'))
    if not passed and (verdict['missed_ids'] or verdict['overdeleted_ids']):
        cleaned = repair_once(job, cleaned, verdict)
        verdict, passed = verify('rechecker', cleaned)
    cleaned.update(id=jid, model=job['model'], semantic_check=verdict, status='passed' if passed else 'audit_failed',
                   semantic_model='mimo-v2.6-pro', temperature='provider_default_omitted', output_length='provider_default_omitted')
    write(output, cleaned)
    return cleaned['status']


def main():
    # Main has drained. Old aux owns only disjoint in-flight IDs and is independently capped at1 start/61sec; global max29RPM + aux max1RPM <=30RPM.
    while True:
        alive = []
        for pid, suffix in [(20209, 'semantic_full.py')]:
            import subprocess
            state = subprocess.run(['ps', '-p', str(pid), '-o', 'args='], capture_output=True, text=True)
            if state.returncode == 0 and suffix in state.stdout:
                alive.append(pid)
        if not alive:
            break
        write(HERE / 'SEMANTIC_GLOBAL_STATUS.json', dict(phase='waiting_old_runners_to_drain', old_pids=alive, at=time.time()))
        time.sleep(5)
    # Leave the old request-start window empty before enabling shared pacing.
    latest = max([p.stat().st_mtime for p in (HERE / 'requests').glob('*/*/[12].json')], default=0)
    if time.time() < latest + 61:
        time.sleep(latest + 61 - time.time())
    lock = (HERE / 'semantic_global.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    editor, checker = (HERE / 'editor_prompt.txt').read_text(), (HERE / 'checker_prompt.txt').read_text()
    import hashlib
    assert hashlib.sha256(editor.encode()).hexdigest() == manifest['editor']['prompt_sha256']
    assert hashlib.sha256(checker.encode()).hexdigest() == manifest['checker']['prompt_sha256']
    pilots = {i for s in manifest['models'].values() for i in s['pilot_ids']}
    delegated = set(json.loads((HERE / 'GLOBAL_DELEGATION.json').read_text())['ids'])
    tasks = [r for r in manifest['inputs'] if r['id'] in delegated]
    write(HERE / 'SEMANTIC_GLOBAL_STATUS.json', dict(phase='running', pid=os.getpid(), total=len(tasks), rows=ROWS, at=time.time()))
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(execute, row, editor, checker): row for row in tasks}
        for future in as_completed(futures):
            row = futures[future]
            try:
                status = future.result()
            except Exception as exc:
                status = 'api_stopped' if STOP.is_set() else 'annotation_error'
                write(HERE / 'cleaned' / (row['id'] + '.json'), dict(id=row['id'], status=status, error=repr(exc)))
            ROWS[row['id']] = status
            write(HERE / 'SEMANTIC_GLOBAL_STATUS.json', dict(phase='running', pid=os.getpid(), total=len(tasks), completed=len(ROWS), rows=ROWS, at=time.time()))
            print(row['id'], status, flush=True)
    write(HERE / 'SEMANTIC_GLOBAL_STATUS.json', dict(phase='api_stopped' if STOP.is_set() else 'completed', total=len(tasks), completed=len(ROWS), rows=ROWS, at=time.time()))


if __name__ == '__main__':
    main()
