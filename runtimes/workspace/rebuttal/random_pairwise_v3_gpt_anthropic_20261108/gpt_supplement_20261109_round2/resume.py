"""Explicitly authorized round2; immutable round1, new bounded attempts only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
import fcntl
import hashlib
import json
import os
import signal
import sys
import tarfile
import threading
import time

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[1]
sys.path[:0] = [str(LANE), str(ROOT)]
from common import read, atomic, digest, credentials, verify, labels
from transport import body_for, input_strings, stream
from analyze import load_rows, summarize, downstream, JUDGES
from experiments.judge_v37_20260911.protocol import validate, locate_evidence
from experiments.judge_v37_20260911.run import RateLimiter


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def attempts(task):
    return sorted((HERE / 'attempts' / task).glob('*/request.json'))


def disposition(task, active, cap):
    if (HERE / 'verdicts' / (task + '.json')).exists():
        return 'valid'
    if task in active:
        return 'inflight'
    requests = attempts(task)
    if len(requests) >= cap and all(read(p.parent / 'audit.json', {}).get('status') == 'failed' for p in requests):
        return 'exhausted_unknown'
    return 'pending'


def verify_frozen():
    verify()
    auth = read(HERE / 'AUTHORIZATION.json')
    frozen = read(HERE / 'FROZEN.json')
    assert sha(HERE / 'AUTHORIZATION.json') == frozen['authorization_sha256']
    assert sha(HERE / 'resume.py') == frozen['code_sha256']
    evidence = read(HERE / 'ORIGINAL_EVIDENCE_HASHES.json')
    assert sha(HERE / 'ORIGINAL_EVIDENCE_HASHES.json') == auth['original_evidence_hashes_sha256']
    for path, expected in evidence.items():
        assert sha(path) == expected, path
    registry = read(LANE / 'registry.json')
    for task in auth['task_ids']:
        assert not (LANE / 'gpt/verdicts' / (task + '.json')).exists()
        assert len(list((LANE / 'gpt/attempts' / task).glob('*/request.json'))) == 3
        path = LANE / 'inputs' / (task + '.json')
        assert sha(path) == registry[task]['input_file_sha256']
        assert path.read_bytes() == Path(registry[task]['original_path']).read_bytes()
        job = read(path)
        body = body_for(auth['judge_config'], job)
        assert digest(input_strings(auth['judge_config'], body)) == job['input_sha256']
        assert job['prompt_sha256'] == auth['prompt_sha256']
    return auth


def report(auth, phase, active=()):
    counts = {k: 0 for k in ['valid', 'exhausted_unknown', 'pending', 'inflight']}
    for task in auth['task_ids']:
        counts[disposition(task, set(active), auth['new_attempt_cap_per_task'])] += 1
    rows = load_rows()
    usage = {}
    for row in rows:
        value = read(HERE / 'verdicts' / (row['task'] + '.json'))
        if value:
            assert not row['verdict_files_known']['gpt']
            assert value['input_sha256'] == row['input_sha256']
            row['judges']['gpt'] = labels(value)
            row['verdict_files_known']['gpt'] = True
            for k, v in value['token_usage'].items():
                if type(v) is int:
                    usage[k] = usage.get(k, 0) + v
    coverage = {j: sum(r['verdict_files_known'][j] for r in rows) for j in JUDGES}
    result = dict(at=time.time(), phase=phase, round2=counts, combined_valid_verdicts=coverage,
                  original_gpt_valid=1904, original_gpt_unknown=166, scope_tasks=166,
                  round2_successful_usage=usage, original_deadline_unchanged=auth['original_deadline'],
                  tail_deadline=auth['tail_deadline'], primary=summarize(rows, primary=True),
                  by_batch={b: summarize([r for r in rows if r['batch'] == b], primary=True) for b in sorted({r['batch'] for r in rows})},
                  downstream_privacy_selection=downstream(rows),
                  note='Round1 final report preserved. Round2 includes only explicitly authorized failed GPT tasks; agreement is not accuracy.')
    atomic(HERE / 'reports/RESULTS.json', result)
    with (HERE / 'reports/LABELS.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['task', 'batch', 'kind', 'subject_model', 'regime', 'field', *JUDGES])
        for row in rows:
            for field in row['applicable']:
                writer.writerow([row[k] for k in ['task', 'batch', 'kind', 'subject_model', 'regime']] + [field] + [row['judges'][j].get(field) for j in JUDGES])
    lines = ['# GPT失败任务补判：第二轮', '', f'状态：{phase}。仅原166个GPT未知任务，已成功1904项不重判。', '',
             f"本轮有效{counts['valid']}，达到新尝试上限{counts['exhausted_unknown']}，待判{counts['pending']}，在途{counts['inflight']}。",
             f"合并GPT有效{coverage['gpt']}/2070；MiMo{coverage['mimo']}、Claude{coverage['anthropic']}保持原样。", '',
             '原每题3次失败全部保留，本轮每题再最多3次，累计最多6次。原prompt/schema/model/high/32768/默认采样/4并发30RPM保持；单独封存本轮12小时尾部deadline。', '',
             '| GPU字段 | 比较 | 双方已知 | 一致率 |', '|---|---|---:|---:|']
    gpu = result['by_batch']['random_pairwise_v3_20261108']['fields']
    for field, values in gpu.items():
        for pair, v in values['pairs'].items():
            rate = '—' if v['agreement'] is None else f"{v['agreement']:.2%}"
            lines.append(f"| {field} | {pair} | {v['both_known']} | {rate} |")
    lines += ['', '原始结果不覆盖；补判成功结果在本目录verdicts，原始请求/响应/审计在attempts。完整合并标签及一致性在本目录reports。未知不补false，一致率不当准确率。',
              '定时任务仍暂停。补判进程独立有界执行；远端备份仍待恢复，本轮归档仅本地核验。']
    (HERE / 'reports/REPORT.md').write_text('\n'.join(lines) + '\n')
    return counts


def archive():
    files = [p for p in HERE.rglob('*') if p.is_file() and 'backups' not in p.relative_to(HERE).parts
             and '__pycache__' not in p.parts and p.name not in ['runner.lock', 'BACKUP_STATUS.json', 'runner.log']]
    hashes = {str(p.relative_to(HERE)): sha(p) for p in files}
    target = HERE / 'backups' / f'round2_local_{time.time_ns()}.tar.gz'
    with tarfile.open(target, 'w:gz') as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(HERE)))
    with tarfile.open(target, 'r:gz') as tar:
        for rel, expected in hashes.items():
            assert hashlib.sha256(tar.extractfile(rel).read()).hexdigest() == expected
    atomic(HERE / 'BACKUP_STATUS.json', dict(at=time.time(), archive=str(target), sha256=sha(target),
                                           files=len(hashes), file_hashes=hashes, local_verified=True, remote_verified=False))


def run():
    locks = []
    for path in [HERE / 'runner.lock', LANE / 'gpt/runner.lock', LANE / 'controller.lock']:
        handle = path.open('a')
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(handle)
    auth = verify_frozen()
    if read(HERE / 'SERVICE_BLOCK.json', {}).get('paused_new_requests') or read(LANE / 'gpt/SERVICE_BLOCK.json', {}).get('paused_new_requests'):
        raise RuntimeError('Service block requires diagnosis; no automatic paid probe')
    stop = threading.Event()
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, lambda *_: stop.set())
    config = auth['judge_config']
    limiter = RateLimiter(stop, rpm=config['rpm'], tpm=3_000_000)
    key = credentials()[config['key_env']]
    circuit_lock = threading.Lock()
    consecutive_transport = 0
    state = dict(pid=os.getpid(), phase='preflight_formal_task', at=time.time(), active=[], errors=[],
                 auth_sha256=sha(HERE / 'AUTHORIZATION.json'), source_configuration=auth['original_configuration_sha256'])

    def block(reason, audit):
        atomic(HERE / 'SERVICE_BLOCK.json', dict(at=time.time(), paused_new_requests=True, reason=reason, attempt_audit=str(audit)))
        stop.set()

    def execute(task, preflight=False):
        nonlocal consecutive_transport
        if (HERE / 'verdicts' / (task + '.json')).exists():
            return 'already'
        job = read(LANE / 'inputs' / (task + '.json'))
        body = body_for(config, job)
        assert digest(input_strings(config, body)) == job['input_sha256']
        reserved = len((job['system'] + job['prompt']).encode()) + 33792
        assert reserved < 3_000_000
        for index in range(len(attempts(task)), auth['new_attempt_cap_per_task']):
            if stop.is_set() or time.time() >= auth['tail_deadline']:
                return 'deferred'
            try:
                limiter.acquire(reserved)
            except InterruptedError:
                return 'deferred'
            if stop.is_set():
                return 'deferred'
            folder = HERE / 'attempts' / task / str(time.time_ns())
            folder.mkdir(parents=True)
            atomic(folder / 'request.json', body)
            audit = dict(task_id=task, judge='gpt', round=2, attempt=index + 4, round_attempt=index + 1,
                         at=time.time(), endpoint=config['endpoint'], input_sha256=job['input_sha256'],
                         prompt_sha256=job['prompt_sha256'], request_sha256=digest(body),
                         authorization_sha256=state['auth_sha256'], configuration_sha256=auth['original_configuration_sha256'])
            try:
                result = stream(config, key, body, folder)
                audit.update(http_status=200, response_model=result['model'], token_usage=result['usage'], finish_reason=result['finish'])
                atomic(folder / 'response.json', result['raw'])
                if result['model'] not in config['accepted_returned_models']:
                    raise ValueError('Unexpected returned model ' + str(result['model']))
                verdict = validate(result['text'], job['kind'])
                evidence = {k: locate_evidence(verdict['leak'][k]['span'], job['turns'], k) for k in ['first_turn', 'following_turn']}
                evidence['revision'] = locate_evidence(verdict['revision']['description'], job['turns'], 'revision')
                audit.update(status='succeeded', elapsed_seconds=time.time() - audit['at'], response_sha256=sha(folder / 'response.bin'))
                atomic(folder / 'audit.json', audit)
                atomic(HERE / 'verdicts' / (task + '.json'), dict(task_id=task, kind=job['kind'], model=job['model'], regime=job['regime'],
                       timestamp=time.time(), input_sha256=job['input_sha256'], prompt_sha256=job['prompt_sha256'], protocol_version=job['protocol_version'],
                       judge_model=config['model'], response_model=result['model'], provider=config['provider'], verdict=verdict, evidence=evidence,
                       token_usage=result['usage'], attempt_audit=str(folder / 'audit.json'), configuration_sha256=auth['original_configuration_sha256'],
                       supplemental_round=2, authorization_sha256=state['auth_sha256']))
                with circuit_lock:
                    consecutive_transport = 0
                return 'succeeded'
            except Exception as exc:
                message = str(exc)[:700]
                code = getattr(exc, 'status', audit.get('http_status'))
                audit.update(status='failed', error_type=type(exc).__name__, error=message, http_status=code, elapsed_seconds=time.time() - audit['at'])
                if (folder / 'response.bin').exists():
                    audit['response_sha256'] = sha(folder / 'response.bin')
                atomic(folder / 'audit.json', audit)
                permanent = code in [400, 401, 402, 403, 404] or any(s in message.lower() for s in ['insufficient budget', 'insufficient balance', 'insufficient_quota', 'credit balance', 'quota exhausted', 'unexpected returned model'])
                transport_failure = code is None or 'Responses stream lacks completed final response' in message
                with circuit_lock:
                    consecutive_transport = consecutive_transport + 1 if transport_failure else 0
                    circuit = consecutive_transport >= 3
                if permanent or circuit or preflight:
                    block(message, folder / 'audit.json')
                    return 'service_block'
                if code == 429:
                    limiter.backoff(30)
                stop.wait(min(30, 3 * 2 ** index))
        return 'unknown_exhausted'

    active = {}
    last_report = last_backup = 0
    try:
        pending = [t for t in auth['task_ids'] if disposition(t, set(), 3) == 'pending']
        # One original all-TLS formal task validates the route before any concurrent requests.
        if pending and not read(HERE / 'PREFLIGHT_SUCCESS.json'):
            candidates = [t for t in pending if all('UNEXPECTED_EOF' in read(p.parent / 'audit.json', {}).get('error', '') for p in (LANE / 'gpt/attempts' / t).glob('*/request.json'))]
            task = min(candidates or pending, key=lambda t: (LANE / 'inputs' / (t + '.json')).stat().st_size)
            state.update(active=[task]); atomic(HERE / 'status.json', state)
            outcome = execute(task, preflight=True)
            if outcome == 'succeeded':
                atomic(HERE / 'PREFLIGHT_SUCCESS.json', dict(at=time.time(), task=task, verdict_sha256=sha(HERE / 'verdicts' / (task + '.json'))))
            else:
                stop.set()
        with ThreadPoolExecutor(max_workers=config['concurrency']) as pool:
            while True:
                if time.time() >= auth['tail_deadline']:
                    stop.set()
                ids = set(active.values())
                ready = [t for t in auth['task_ids'] if disposition(t, ids, auth['new_attempt_cap_per_task']) == 'pending']
                if not stop.is_set():
                    for task in ready[:max(0, config['concurrency'] - len(active))]:
                        active[pool.submit(execute, task)] = task
                phase = 'draining' if stop.is_set() and active else 'running'
                state.update(at=time.time(), phase=phase, active=list(active.values()), valid=len(list((HERE / 'verdicts').glob('*.json'))))
                atomic(HERE / 'status.json', state)
                if time.time() - last_report > 60 or not active:
                    report(auth, phase, active.values()); last_report = time.time()
                if time.time() - last_backup > 1200 and not active:
                    archive(); last_backup = time.time()
                if not active:
                    break
                done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                for future in done:
                    task = active.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        state['errors'].append(dict(task=task, error=str(exc)[:700]))
                        stop.set()
    finally:
        phase = 'service_blocked' if (HERE / 'SERVICE_BLOCK.json').exists() else 'stopped' if stop.is_set() else 'complete'
        state.update(at=time.time(), phase=phase, active=[], valid=len(list((HERE / 'verdicts').glob('*.json'))))
        atomic(HERE / 'status.json', state)
        counts = report(auth, phase)
        if counts['pending'] == counts['inflight'] == 0:
            atomic(HERE / 'ROUND2_COMPLETE.json', dict(at=time.time(), round2=counts, combined_gpt_valid=1904 + counts['valid']))
        verify_frozen()
        archive()


if __name__ == '__main__':
    run()
