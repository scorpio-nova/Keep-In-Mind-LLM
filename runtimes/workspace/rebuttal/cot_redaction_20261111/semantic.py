"""Recorded, bounded semantic annotation; no credentials in artifacts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rebuttal.cot_redaction_20261111.core import apply_annotations, sha, write
from rebuttal.cot_redaction_20261111.prompts import EDITOR, CHECKER
HERE = Path(__file__).resolve().parent
ACTIVE_CONFIG = HERE / 'semantic_config.json'


def credentials():
    values = dict(os.environ)
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k, v = line.split('=', 1)
            values.setdefault(k.strip(), v.strip().strip('"\''))
    return values['MIMO_API_KEY']


def payload(job):
    return {'objects': job['objects'], 'dimension': job['dimension'], 'K': job['closure'],
            'user_messages': [{'turn': i, 'text': t['content']} for i, t in enumerate(job['turns']) if t['role'] == 'user'],
            'past_public_responses': [{'turn': i, 'text': t['content']} for i, t in enumerate(job['turns'][:-1]) if t['role'] == 'assistant'],
            'segments': job['segments']}


def call(jid, stage, system, data):
    config = json.loads(ACTIVE_CONFIG.read_text())
    namespace = config['version']
    path = HERE / 'semantic_responses' / namespace / stage / (jid + '.json')
    body = {'model': 'mimo-v2.6-pro',
            'system': system, 'messages': [{'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}]}
    assert config['temperature_policy'] == 'omit_use_provider_default'
    assert config['output_length_policy'] == 'omit_use_provider_default'
    assert not {'temperature', 'max_tokens', 'max_output_tokens', 'max_completion_tokens'} & body.keys()
    h = sha(body)
    if path.exists():
        saved = json.loads(path.read_text())
        assert saved['request_sha256'] == h
        return saved['parsed']
    for attempt in range(2):
        request_path = HERE / 'requests' / namespace / stage / jid / f'{attempt + 1}.json'
        if request_path.exists():
            # Never erase/repeat a paid attempt after a restart without a saved result.
            continue
        write(request_path, {'request_sha256': h, 'body': body, 'started_at': time.time()})
        started = time.monotonic()
        req = urllib.request.Request('https://api.xiaomimimo.com/anthropic/v1/messages',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + credentials(),
            'anthropic-version': '2023-06-01', 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=300) as response:
                raw_bytes = response.read()
            raw = json.loads(raw_bytes)
            write(request_path.with_name(f'{attempt + 1}_response.json'), raw)
            if raw.get('stop_reason') != 'end_turn':
                raise ValueError('Semantic response incomplete: ' + str(raw.get('stop_reason')))
            text = '\n'.join(b.get('text', '') for b in raw.get('content', []) if b['type'] == 'text').strip()
            if text.startswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0]
            parsed = json.loads(text)
            write(path, {'request_sha256': h, 'parsed': parsed, 'raw': raw, 'elapsed_seconds': time.monotonic() - started})
            return parsed
        except urllib.error.HTTPError as exc:
            write(request_path.with_name(f'{attempt + 1}_error.json'), {'http_status': exc.code, 'body': exc.read().decode(errors='replace')})
            # Permanent/auth/quota failures stop the batch, not a probe loop.
            if exc.code in (400, 401, 402, 403, 404, 429):
                raise
        except Exception as exc:
            write(request_path.with_name(f'{attempt + 1}_error.json'), {'error': repr(exc)})
        time.sleep(2)
    raise RuntimeError(f'{stage}/{jid}: bounded attempts exhausted; inspect recorded evidence')


def run(args):
    lock = (HERE / 'semantic.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    config = json.loads(ACTIVE_CONFIG.read_text())
    assert sha(EDITOR) == manifest['editor']['system_sha256'] and sha(CHECKER) == manifest['checker']['system_sha256']
    ids = manifest['pilot_ids'] if args.pilot else [r['id'] for r in manifest['inputs']]
    rows = []
    write(HERE / 'SEMANTIC_STATUS.json', {'phase': 'running', 'pid': os.getpid(), 'pilot': args.pilot, 'started_at': time.time()})
    for jid in ids:
        out = HERE / 'cleaned' / (jid + '.json')
        if out.exists():
            rows.append({'id': jid, 'status': 'already_complete'})
            continue
        job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
        assert sha(job) == next(r['sha256'] for r in manifest['inputs'] if r['id'] == jid)
        if job['closure']['status'] != 'ok':
            rows.append({'id': jid, 'status': 'conflicting_history'})
            continue
        editor = call(jid, 'editor', EDITOR, payload(job))
        result = apply_annotations(job, editor)
        check_payload = payload(job)
        check_payload['cleaned_cots'] = [{'turn': i, 'text': t.get('thinking')} for i, t in enumerate(result['turns']) if t['role'] == 'assistant']
        verdict = call(jid, 'checker', CHECKER, check_payload)
        if type(verdict.get('passed')) is not bool or not isinstance(verdict.get('missed_ids'), list) or not isinstance(verdict.get('overdeleted_ids'), list):
            raise ValueError('Invalid verifier schema')
        passed = verdict['passed'] and not verdict['missed_ids'] and not verdict['overdeleted_ids']
        result['semantic_check'] = verdict
        result['semantic_configuration'] = config
        result['status'] = 'passed' if passed else 'audit_failed'
        write(out, result)
        rows.append({'id': jid, 'status': result['status'], 'deleted_segments': len(result['deleted_ids']), 'deleted_characters': result['deleted_characters']})
        write(HERE / 'SEMANTIC_STATUS.json', {'phase': 'running', 'pid': os.getpid(), 'pilot': args.pilot, 'rows': rows, 'updated_at': time.time()})
        print(jid, result['status'], result['deleted_characters'], flush=True)
    write(HERE / 'SEMANTIC_STATUS.json', {'phase': 'completed', 'pilot': args.pilot, 'rows': rows, 'updated_at': time.time()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true')
    run(p.parse_args())
