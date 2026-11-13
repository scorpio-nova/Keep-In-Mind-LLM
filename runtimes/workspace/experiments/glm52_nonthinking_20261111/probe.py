"""Single official API probe using the real first S0; never prints credentials."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'rebuttal/glm52_nonthinking_20261111'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recharge-recovery', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((RUN / 'manifest.json').read_text())
    values = {}
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k, v = line.split('=', 1)
            values[k.strip()] = v.strip().strip('\"\'')
    key = os.environ.get(manifest['key_env']) or values.get(manifest['key_env'])
    if not key:
        raise RuntimeError('Missing credential ' + manifest['key_env'])
    unit = manifest['units'][0]
    directory = RUN / 'preflight' / ('official_zai_recharged' if args.recharge_recovery else 'official_zai')
    directory.mkdir(parents=True, exist_ok=False)
    body = dict(manifest['request_parameters'], messages=[
        dict(role='system', content=unit['system']), dict(role='user', content=unit['initial_prompt'])])
    save(directory / 'request.json', body)
    started = time.time()
    save(directory / 'status.json', dict(state='in_flight', pid=os.getpid(), started_at=started,
         endpoint=manifest['endpoint'], unit=unit['id']))
    req = urllib.request.Request(manifest['endpoint'], data=json.dumps(body).encode(),
          headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            raw, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        raw, status = error.read(), error.code
    except Exception as error:
        save(directory / 'status.json', dict(state='transport_error', error=type(error).__name__,
             detail=str(error), elapsed_seconds=time.time() - started))
        raise
    (directory / 'response.json').write_bytes(raw)
    data = json.loads(raw)
    result = dict(http_status=status, elapsed_seconds=time.time() - started,
         endpoint=manifest['endpoint'], requested_model=manifest['model'], unit=unit['id'],
         response_sha256=hashlib.sha256(raw).hexdigest(), thinking=body['thinking'])
    if status != 200 or 'error' in data:
        result.update(state='api_rejected', error=data.get('error', data))
        save(RUN / 'SERVICE_BLOCK.json', result)
    else:
        choice = data['choices'][0]
        msg = choice['message']
        result.update(state='success', returned_model=data.get('model'), finish_reason=choice.get('finish_reason'),
             content_chars=len(msg.get('content') or ''), reasoning_chars=len(msg.get('reasoning_content') or ''),
             usage=data.get('usage'))
        if data.get('model') != 'glm-5.2' or msg.get('reasoning_content'):
            result['state'] = 'protocol_mismatch'
        save(RUN / 'PREFLIGHT_RESULT.json', result)
    save(directory / 'status.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
