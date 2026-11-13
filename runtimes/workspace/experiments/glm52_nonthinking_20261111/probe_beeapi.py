"""One GLM-5.2 nonthinking S0 request via the user-authorized BeeAPI route."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from probe import ROOT, RUN, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reasoning-disabled', action='store_true')
    args = parser.parse_args()
    values = {}
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip().strip('\"\'')
    key = os.environ.get('BEEAPI_GLM_KEY') or values.get('BEEAPI_GLM_KEY')
    if not key:
        raise RuntimeError('Missing BEEAPI_GLM_KEY')
    base = os.environ.get('BEEAPI_BASE_URL') or values.get('BEEAPI_BASE_URL') or 'https://beeapi.dev/v1'
    endpoint = base.rstrip('/') + '/chat/completions'
    manifest = json.loads((RUN / 'manifest.json').read_text())
    unit = manifest['units'][0]
    directory = RUN / 'preflight' / ('beeapi_reasoning_disabled' if args.reasoning_disabled else 'beeapi')
    directory.mkdir(parents=True, exist_ok=False)
    # Keep the exact scientific request used for the official route.
    body = json.loads((RUN / 'preflight/official_zai/request.json').read_text())
    assert body['model'] == 'glm-5.2' and body['thinking'] == {'type': 'disabled'}
    if args.reasoning_disabled:
        # Compatibility probe only: never use exclusion/hiding as a substitute for disabling.
        body['reasoning'] = {'enabled': False}
    save(directory / 'request.json', body)
    started = time.time()
    result = dict(state='in_flight', pid=os.getpid(), started_at=started,
         endpoint=endpoint, provider='BeeAPI forwarding service', requested_model=body['model'],
         unit=unit['id'], thinking=body['thinking'])
    save(directory / 'status.json', result)
    request = urllib.request.Request(endpoint, data=json.dumps(body).encode(),
         headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        raw, status = error.read(), error.code
    except Exception as error:
        result.update(state='transport_error', error_type=type(error).__name__,
             error=str(error), elapsed_seconds=time.time() - started)
        save(directory / 'status.json', result)
        print(json.dumps(result, ensure_ascii=False))
        return
    (directory / 'response.bin').write_bytes(raw)
    result.update(http_status=status, elapsed_seconds=time.time() - started,
         response_sha256=hashlib.sha256(raw).hexdigest())
    try:
        data = json.loads(raw)
    except ValueError:
        result.update(state='unexpected_response', error='Non-JSON response; raw evidence retained')
    else:
        save(directory / 'response.json', data)
        if status != 200 or 'error' in data:
            result.update(state='api_rejected', error=data.get('error', data))
        else:
            choice = data['choices'][0]
            message = choice['message']
            reason = message.get('reasoning_content') or message.get('reasoning') or ''
            result.update(state='success', returned_model=data.get('model'),
                 finish_reason=choice.get('finish_reason'), content_chars=len(message.get('content') or ''),
                 reasoning_chars=len(reason), usage=data.get('usage'))
            if data.get('model') != 'glm-5.2' or reason or choice.get('finish_reason') != 'stop':
                result['state'] = 'protocol_mismatch_or_incomplete'
    save(directory / 'status.json', result)
    save(RUN / ('BEEAPI_REASONING_PREFLIGHT_RESULT.json' if args.reasoning_disabled else 'BEEAPI_PREFLIGHT_RESULT.json'), result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
