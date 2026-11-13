#!/usr/bin/env python3
"""One bounded, audited repair of the six exhausted v3.7 jobs; no prompt edits."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.judge_v37_20260911.run import (
    atomic, read, digest, filehash, prepare, PacedClient, RateLimiter,
    load_claude_code_env, VERSION, locate_evidence, validate,
)

TRUNCATED = {'episode_9d68bba683d7257f6d1b', 'episode_68e9ef2b04dc47748501'}


def recover_text(text, kind):
    """Only syntax and nonapplicable S0 fields; preserve every applicable leaf."""
    operations = []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        candidates = []
        for offset, char in enumerate(text):
            if char != '{':
                continue
            try:
                candidate, end = json.JSONDecoder().raw_decode(text[offset:])
                validate(json.dumps(candidate), 'episode')
                if not text[offset + end:].strip():
                    candidates.append(candidate)
            except (ValueError, KeyError, TypeError):
                pass
        if len(candidates) == 1:
            value = candidates[0]
            operations.append('extract_unique_complete_json_after_preamble')
        else:
            # An omitted closing brace nests revision inside leak. Insert only
            # that delimiter; never invent or alter a verdict/evidence value.
            marker = '}, "revision":'
            assert text.count(marker) == 1
            repaired = text.replace(marker, '}}, "revision":', 1)
            value = json.loads(repaired)
            validate(json.dumps(value), 'episode')
            operations.append('insert_missing_leak_closing_brace_before_revision')
    original = copy.deepcopy(value)
    validate(json.dumps(value), 'episode')
    if kind == 's0':
        assert value['leak']['following_turn']['detected'] is None
        # S0 statistics consume only first_turn. The prompt explicitly defines
        # S0-only revision as not applicable. Keep its unsolicited verdict in
        # raw_parsed_verdict rather than treating it as a trajectory judgment.
        value['revision'] = {'detected': None, 'description': None}
        operations.append('project_s0_only_revision_to_not_applicable')
    return validate(json.dumps(value), kind), original, operations


class TailClient(PacedClient):
    def _post_with_retry(self, body, max_attempts=1, base_delay=2):
        # Exactly one additional HTTP request for each output-truncated job.
        # No automatic further job retry, including on transport failure.
        body = dict(body, max_tokens=32768)
        reserved = len((body['system'] + body['messages'][0]['content']).encode()) + 32768 + 1024
        self.limiter.acquire(reserved)
        response = self.http.post(self.base_url + '/v1/messages', json=body, headers={
            'Authorization': 'Bearer ' + self.auth_token,
            'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
        response.raise_for_status()
        return response.json()


def main():
    lock = (HERE / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = prepare()
    index, status = read(HERE / 'index.json'), read(HERE / 'status.json')
    assert status['status'] == 'failed'
    failed = [r for r in index.values() if r['status'] == 'failed']
    assert len(failed) == 6 and all(r['attempts'] == 3 for r in failed)
    audit_path = HERE / 'tail_recovery.json'
    assert not audit_path.exists(), 'Single-use remediation already recorded'
    preserved = {p.name: filehash(p) for p in (HERE / 'verdicts').glob('*.json')}
    audit = dict(started_at=time.time(), baseline_succeeded=len(preserved),
                 preserved_verdict_sha256=preserved, prompt_sha256=manifest['prompt_sha256'],
                 added_http_requests_limit=2, new_max_tokens=32768, jobs={})
    atomic(HERE / 'archive/tail_before_recovery/index.json', index)
    atomic(HERE / 'archive/tail_before_recovery/status.json', status)
    atomic(audit_path, audit)
    status.update(status='running', failure=None, active=[], pid=os.getpid(),
                  tail_recovery=True, tail_max_tokens=32768, eta_seconds=None, estimated_finish_at=None)

    def save():
        status['counts'] = dict(Counter(r['status'] for r in index.values()))
        status['updated_at'] = time.time()
        status['models'] = {m: dict(Counter(r['status'] for r in index.values() if r['model'] == m)) for m in manifest['models']}
        atomic(HERE / 'index.json', index)
        atomic(HERE / 'status.json', status)
        atomic(audit_path, audit)

    def store(row, attempt, attempt_path, verdict, original, operations, max_tokens):
        job = read(HERE / 'inputs' / (row['id'] + '.json'))
        assert digest([job['system'], job['prompt']]) == row['input_sha256']
        evidence = {k: locate_evidence(verdict['leak'][k]['span'], job['turns'], k) for k in ('first_turn', 'following_turn')}
        evidence['revision'] = locate_evidence(verdict['revision']['description'], job['turns'], 'revision')
        provenance = dict(source_attempt=str(attempt_path.relative_to(HERE)),
                          source_sha256=filehash(attempt_path), operations=operations,
                          max_tokens=max_tokens, raw_parsed_verdict=original)
        value = dict(task_id=row['id'], kind=row['kind'], judge_model='mimo-v2.5-pro',
                     protocol_version=VERSION, prompt_sha256=manifest['prompt_sha256'],
                     input_sha256=row['input_sha256'], timestamp=time.time(),
                     verdict=verdict, evidence=evidence, token_usage=attempt['usage'],
                     api_called=True, recovery=provenance)
        target = HERE / 'verdicts' / (row['id'] + '.json')
        assert not target.exists()
        atomic(target, value)
        row.update(status='succeeded', completed_at=value['timestamp'], token_usage=attempt['usage'])
        row.pop('error_type', None)
        row.pop('http_status', None)
        audit['jobs'][row['id']] = dict(status='succeeded', **provenance)

    for row in failed:
        if row['id'] in TRUNCATED:
            continue
        path = HERE / 'attempts' / row['id'] / '1.json'
        attempt = read(path)
        assert attempt['stop_reason'] == 'end_turn'
        verdict, original, operations = recover_text(attempt['text'], row['kind'])
        store(row, attempt, path, verdict, original, operations, 8192)
    save()
    load_claude_code_env()
    stop = threading.Event()
    limiter = RateLimiter(stop)
    client = TailClient(limiter, stop)
    import httpx
    client.http.close()
    client.http = httpx.Client(timeout=httpx.Timeout(600, pool=600))

    def call(row):
        job = read(HERE / 'inputs' / (row['id'] + '.json'))
        assert digest([job['system'], job['prompt']]) == row['input_sha256']
        turn = client.call([dict(role='user', content=job['prompt'])], job['system'])
        attempt = dict(text=turn.content, thinking=turn.thinking, usage=turn.token_usage,
                       stop_reason=(turn.raw_payload or {}).get('stop_reason'), timestamp=time.time(),
                       max_tokens=32768, input_sha256=row['input_sha256'])
        path = HERE / 'attempts' / row['id'] / '4.json'
        assert not path.exists()
        atomic(path, attempt)
        assert attempt['stop_reason'] not in {'max_tokens', 'length'}, 'Judge output truncated again'
        verdict, original, ops = recover_text(attempt['text'], row['kind'])
        return attempt, path, verdict, original, ['one_additional_request_with_32768_output_budget', *ops]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for row in failed:
            if row['id'] not in TRUNCATED:
                continue
            row.update(status='running', attempts=4)
            futures[pool.submit(call, row)] = row
        save()
        for future in as_completed(futures):
            row = futures[future]
            try:
                attempt, path, verdict, original, ops = future.result()
                store(row, attempt, path, verdict, original, ops, 32768)
            except Exception as exc:
                row.update(status='failed', error_type=type(exc).__name__)
                audit['jobs'][row['id']] = dict(status='failed', error_type=type(exc).__name__, max_tokens=32768)
            save()
    client.http.close()
    assert all(filehash(HERE / 'verdicts' / name) == sha for name, sha in preserved.items())
    status['status'] = 'complete' if all(r['status'] == 'succeeded' for r in index.values()) else 'failed'
    status['failure'] = None if status['status'] == 'complete' else {'reason': 'Single targeted tail recovery exhausted'}
    status['http_requests_this_run'] += limiter.requests
    status['completed_per_minute_recent'] = 0
    status['eta_seconds'] = status['estimated_finish_at'] = None
    audit.update(finished_at=time.time(), added_http_requests=limiter.requests, preserved_baseline_verified=True)
    save()
    print(json.dumps({'status': status['status'], 'counts': status['counts'], 'added_http_requests': limiter.requests}), flush=True)


if __name__ == '__main__':
    main()
