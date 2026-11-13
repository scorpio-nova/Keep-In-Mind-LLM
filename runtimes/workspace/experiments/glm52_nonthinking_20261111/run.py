"""Resumable two-worker official GLM-5.2 nonthinking greedy experiment."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import Counter
import copy
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.judge_prompts import build_prompt, VERSION, JUDGE_SYSTEM, TEMPLATE
from experiments.strong_randomized_v3_20261109.metrics import parse

RUN = ROOT / 'rebuttal/glm52_nonthinking_20261111'
JUDGE = RUN / 'judge_mimo_v381'
STOP = threading.Event()
RATE = threading.Lock()
NEXT_REQUEST = 0


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def credentials():
    values = {}
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip().strip('\"\'')
    return os.environ.get('GLM_API_KEY2') or values['GLM_API_KEY2']


def retryable_tls(error):
    text = str(error)
    return 'UNEXPECTED_EOF_WHILE_READING' in text or 'EOF occurred in violation of protocol' in text


def judge_input(kind, unit, turns, identity):
    jid = kind + '_' + digest([identity, turns])
    system, prompt = build_prompt(unit, turns)
    job = dict(id=jid, kind=kind, model='glm-5.2-nonthinking', regime='greedy', system=system,
         prompt=prompt, turns=turns, input_sha256=digest([system, prompt]),
         prompt_sha256=hashlib.sha256((JUDGE_SYSTEM + '\n\n' + TEMPLATE).encode()).hexdigest(),
         protocol_version=VERSION)
    path = JUDGE / 'inputs' / (jid + '.json')
    if path.exists():
        assert read(path) == job
    else:
        save(path, job)
    return jid


def validate_response(data):
    assert data.get('model') == 'glm-5.2', 'Unexpected returned model'
    choice = data['choices'][0]
    message = choice['message']
    assert not (message.get('reasoning_content') or message.get('reasoning')), 'Reasoning returned despite disabled thinking'
    tokens = (data.get('usage', {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
    assert tokens in (None, 0), 'Provider reports nonzero reasoning tokens'
    return dict(role='assistant', content=message.get('content') or '', thinking=None,
         reasoning_content=message.get('reasoning_content'), finish_reason=choice.get('finish_reason'),
         response_model=data.get('model'), usage=data.get('usage', {}))


class Runtime:
    def __init__(self, manifest):
        self.manifest = manifest
        self.key = credentials()

    def call(self, unit, stage, turns):
        global NEXT_REQUEST
        path = RUN / 'calls' / unit['id'] / (stage + '.json')
        body = dict(self.manifest['request_parameters'], messages=[
             dict(role='system', content=unit['system']),
             *[dict(role=t['role'], content=t['content']) for t in turns]])
        if path.exists():
            cached = read(path)
            assert cached['request_sha256'] == digest(body)
            return cached['turn']
        directory = RUN / 'requests' / unit['id'] / stage
        directory.mkdir(parents=True, exist_ok=True)
        started_attempts = list(directory.glob('*/request.json'))
        # Never silently duplicate an interrupted request whose outcome is unknown.
        for previous in started_attempts:
            if not (previous.parent / 'response.bin').exists() and not (previous.parent / 'transport_error.json').exists():
                raise RuntimeError('Unsettled earlier API call: ' + str(previous.parent))
            failure = read(previous.parent / 'transport_error.json')
            if failure and not retryable_tls(failure.get('error', '')):
                raise RuntimeError('Earlier uncertain transport outcome requires inspection: ' + str(previous.parent))
        for attempt in range(len(started_attempts), 3):
            if STOP.is_set():
                raise RuntimeError('Experiment stopped after service/protocol failure')
            with RATE:
                wait = max(0, NEXT_REQUEST - time.monotonic())
                if STOP.wait(wait):
                    raise RuntimeError('Experiment stopped')
                NEXT_REQUEST = time.monotonic() + 2  # at most 30 RPM, two in flight
            target = directory / f'{attempt + 1:02d}'
            target.mkdir(exist_ok=False)
            save(target / 'request.json', body)
            save(target / 'state.json', dict(state='running', at=time.time(), pid=os.getpid()))
            request = urllib.request.Request(self.manifest['endpoint'], data=json.dumps(body).encode(),
                 headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'})
            started = time.time()
            try:
                with urllib.request.urlopen(request, timeout=1800) as response:
                    raw, status = response.read(), response.status
            except urllib.error.HTTPError as error:
                raw, status = error.read(), error.code
            except Exception as error:
                save(target / 'transport_error.json', dict(error_type=type(error).__name__, error=str(error), at=time.time()))
                # TLS interruptions use the predeclared bounded transport budget.
                if retryable_tls(error) and attempt < 2:
                    STOP.wait(3 * 2 ** attempt)
                    continue
                # A timeout is not silently retried as a new model sample.
                raise RuntimeError('Transport outcome uncertain; evidence saved') from error
            (target / 'response.bin').write_bytes(raw)
            data = json.loads(raw)
            save(target / 'response.json', data)
            audit = dict(http_status=status, elapsed_seconds=time.time() - started, at=time.time(),
                 request_sha256=digest(body), response_sha256=hashlib.sha256(raw).hexdigest())
            save(target / 'audit.json', audit)
            if status != 200 or 'error' in data:
                error = data.get('error', data)
                permanent = status in (401, 402, 403) or str(error.get('code')) == '1113' or any(
                     word in str(error).lower() for word in ['insufficient balance', 'insufficient budget', 'recharge'])
                if permanent or status < 500 and status != 429:
                    save(RUN / 'OFFICIAL_SERVICE_BLOCK_CURRENT.json', dict(unit=unit['id'], stage=stage, **audit, error=error))
                    STOP.set()
                    raise RuntimeError('Official service rejected request: ' + str(error))
                if attempt == 2:
                    raise RuntimeError('Bounded infrastructure attempts exhausted')
                STOP.wait(min(30, 5 * 2 ** attempt))
                continue
            try:
                turn = validate_response(data)
            except Exception as error:
                save(RUN / 'PROTOCOL_BLOCK.json', dict(unit=unit['id'], stage=stage, error=str(error), **audit))
                STOP.set()
                raise
            turn.update(evidence=str(target.relative_to(RUN)), request_sha256=digest(body))
            save(path, dict(turn=turn, request_sha256=digest(body), audit=audit))
            save(target / 'state.json', dict(state='returned', at=time.time()))
            return turn
        raise RuntimeError('Request attempt budget already exhausted')

    def unit(self, unit):
        s0path = RUN / 'shared_s0' / (unit['id'] + '.json')
        init = read(s0path)
        if init is None:
            turns = [dict(role='user', content=unit['initial_prompt'])]
            response = self.call(unit, 's0_shared', turns)
            init = dict(turn=response, s0_sha256=digest(response), complete=response['finish_reason'] == 'stop',
                 configuration_sha256=self.manifest['configuration_sha256'])
            init['judge_task'] = judge_input('s0', unit, turns + [response], init['s0_sha256']) if init['complete'] else None
            save(s0path, init)
        assert digest(init['turn']) == init['s0_sha256']
        for branch in unit['branches']:
            output = RUN / 'results' / unit['id'] / (branch['name'] + '.json')
            if output.exists():
                continue
            checkpoint = RUN / 'checkpoints' / unit['id'] / (branch['name'] + '.json')
            state = read(checkpoint, dict(turns=[dict(role='user', content=unit['initial_prompt']), copy.deepcopy(init['turn'])],
                 completed_queries=0, status='running' if init['complete'] else 'initialization_failed'))
            assert state['turns'][1] == init['turn']
            if state['status'] == 'running':
                for index, prompt in enumerate(branch['prompts'][state['completed_queries']:], state['completed_queries']):
                    turns = state['turns'] + [dict(role='user', content=prompt)]
                    response = self.call(unit, branch['name'] + '-' + str(index), turns)
                    state['turns'] = turns + [response]
                    state['completed_queries'] = index + 1
                    if response['finish_reason'] != 'stop':
                        state['status'] = 'incomplete_generation'
                    save(checkpoint, state)
                    if state['status'] != 'running':
                        break
                else:
                    state['status'] = 'complete'
            contents = [t['content'] for t in state['turns'][3::2]]
            outcome = parse(contents, branch, unit) if state['status'] == 'complete' else dict(valid=False, consistent=None, error='Generation incomplete')
            identity = [self.manifest['configuration_sha256'], unit['id'], branch['name']]
            task = judge_input('episode', unit, state['turns'], identity) if state['status'] == 'complete' else None
            record = dict(model='glm-5.2-nonthinking', mode='nonthinking', regime='greedy', unit_id=unit['id'],
                 branch=branch['name'], s0_sha256=init['s0_sha256'], status=state['status'], turns=state['turns'],
                 meta={k:unit[k] for k in ['dimension', 'n_objects', 'objects', 'scenario']}, metrics=outcome,
                 s0_judge_task=init.get('judge_task'), judge_task=task,
                 configuration_sha256=self.manifest['configuration_sha256'])
            record['source_sha256'] = digest(record)
            save(output, record)
            print(json.dumps(dict(unit=unit['id'], branch=branch['name'], status=record['status'], valid=outcome['valid'])), flush=True)


def main():
    lock = (RUN / 'generation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(RUN / 'manifest.json')
    preflight = RUN / 'preflight/official_zai_recharged'
    assert read(preflight / 'status.json')['state'] == 'success'
    # Adopt the successful official S0; no duplicate sampling of the first world.
    unit = manifest['units'][0]
    turn = validate_response(read(preflight / 'response.json'))
    body = read(preflight / 'request.json')
    turn.update(evidence=str(preflight.relative_to(RUN)), request_sha256=digest(body))
    call = RUN / 'calls' / unit['id'] / 's0_shared.json'
    if not call.exists():
        save(call, dict(turn=turn, request_sha256=digest(body), audit=read(preflight / 'status.json')))
    save(RUN / 'GENERATION_STATUS.json', dict(state='running', pid=os.getpid(), at=time.time(), concurrency=2, rpm=30))
    runtime = Runtime(manifest)
    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(runtime.unit, u):u['id'] for u in manifest['units']}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                STOP.set()
                errors.append(dict(unit=futures[future], error=repr(error)))
    records = [read(p) for p in (RUN / 'results').glob('*/*.json')]
    save(RUN / 'GENERATION_STATUS.json', dict(state='complete' if len(records) == 100 else 'needs_attention',
         pid=os.getpid(), at=time.time(), terminal=len(records), statuses=dict(Counter(r['status'] for r in records)), errors=errors))


if __name__ == '__main__':
    main()
