"""Test native Messages transport for BeeAPI's zhipu_anthropic GLM route."""
import json
import os
import time
import urllib.error
import urllib.request
import hashlib
from probe import ROOT, RUN, save


def main():
    values = {}
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip().strip('\"\'')
    key = os.environ.get('BEEAPI_GLM_KEY') or values['BEEAPI_GLM_KEY']
    base = os.environ.get('BEEAPI_BASE_URL') or values.get('BEEAPI_BASE_URL') or 'https://beeapi.dev/v1'
    endpoint = base.rstrip('/') + '/messages'
    old = json.loads((RUN / 'preflight/beeapi/request.json').read_text())
    body = dict(model='glm-5.2', system=old['messages'][0]['content'], messages=old['messages'][1:],
         thinking={'type': 'disabled'}, max_tokens=old['max_tokens'], temperature=0, stream=False)
    directory = RUN / 'preflight/beeapi_messages'
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / 'request.json', body)
    result = dict(state='in_flight', pid=os.getpid(), endpoint=endpoint, started_at=time.time(),
         requested_model=body['model'], thinking=body['thinking'], transport='native_messages')
    save(directory / 'status.json', result)
    req = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers={
         'x-api-key': key, 'anthropic-version': '2023-06-01', 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            raw, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        raw, status = error.read(), error.code
    except Exception as error:
        result.update(state='transport_error', error=str(error))
        save(directory / 'status.json', result)
        print(json.dumps(result, ensure_ascii=False))
        return
    (directory / 'response.bin').write_bytes(raw)
    data = json.loads(raw)
    save(directory / 'response.json', data)
    result.update(http_status=status, elapsed_seconds=time.time() - result['started_at'],
         response_sha256=hashlib.sha256(raw).hexdigest())
    if status != 200 or 'error' in data:
        result.update(state='api_rejected', error=data.get('error', data))
    else:
        blocks = data.get('content', [])
        result.update(returned_model=data.get('model'), stop_reason=data.get('stop_reason'),
             block_types=[b.get('type') for b in blocks],
             reasoning_chars=sum(len(b.get('thinking', '')) for b in blocks),
             content_chars=sum(len(b.get('text', '')) for b in blocks), usage=data.get('usage'))
        result['state'] = 'success' if result['reasoning_chars'] == 0 and data.get('stop_reason') == 'end_turn' else 'thinking_still_present_or_incomplete'
    save(directory / 'status.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
