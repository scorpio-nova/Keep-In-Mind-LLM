"""Native Responses/Messages SSE, with original wire bytes retained verbatim."""
import json
import time
import urllib.request
import urllib.error


class TransportError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def body_for(config, job):
    if config['transport'] == 'responses':
        return dict(model=config['model'], instructions=job['system'],
            input=[dict(role='user', content=job['prompt'])],
            max_output_tokens=config['max_tokens'], reasoning=dict(effort=config['effort']),
            text=dict(format=dict(type='json_object')), store=False, stream=True)
    return dict(model=config['model'], system=job['system'],
        messages=[dict(role='user', content=job['prompt'])], max_tokens=config['max_tokens'],
        thinking=dict(type='adaptive'), output_config=dict(effort=config['effort']), stream=True)


def input_strings(config, body):
    if config['transport'] == 'responses':
        return [body['instructions'], body['input'][0]['content']]
    return [body['system'], body['messages'][0]['content']]


def interpret(config, events):
    if config['transport'] == 'responses':
        final = None
        for event in events:
            if event.get('type') in ['error', 'response.failed'] or event.get('error'):
                raise TransportError('Provider SSE error: '+str(event)[:600], 200)
            if event.get('type') == 'response.completed': final = event['response']
        if final is None or final.get('status') != 'completed':
            raise TransportError('Responses stream lacks completed final response', 200)
        text = ''.join(block.get('text', '') for item in final.get('output', [])
            if item.get('type') == 'message' for block in item.get('content', [])
            if block.get('type') == 'output_text')
        return dict(raw=final, model=final.get('model'), usage=final.get('usage'), text=text, finish='completed')
    message = None; blocks = {}; stopped = False
    for event in events:
        kind = event.get('type')
        if kind == 'error' or event.get('error'):
            raise TransportError('Provider SSE error: '+str(event)[:600], 200)
        if kind == 'message_start': message = dict(event['message'])
        elif kind == 'content_block_start': blocks[event['index']] = dict(event['content_block'])
        elif kind == 'content_block_delta':
            block=blocks[event['index']];delta=event['delta']
            for key in ['text', 'thinking', 'signature']:
                if key in delta:block[key]=block.get(key,'')+delta[key]
        elif kind == 'message_delta' and message is not None:
            message.update(event.get('delta', {}));message.setdefault('usage', {}).update(event.get('usage', {}))
        elif kind == 'message_stop': stopped = True
    if message is None or not stopped or message.get('stop_reason') != 'end_turn':
        raise TransportError('Messages stream incomplete/truncated: '+str(message and message.get('stop_reason')), 200)
    message['content']=[blocks[k] for k in sorted(blocks)]
    text=''.join(b.get('text','') for b in message['content'] if b.get('type')=='text')
    return dict(raw=message,model=message.get('model'),usage=message.get('usage'),text=text,finish='end_turn')


def stream(config, key, body, directory):
    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
    if config['transport']=='messages':headers['anthropic-version']='2023-06-01'
    request=urllib.request.Request(config['endpoint'],data=json.dumps(body).encode(),headers=headers)
    try:response=urllib.request.urlopen(request,timeout=1800)
    except urllib.error.HTTPError as exc:
        raw=exc.read();(directory/'response.bin').write_bytes(raw)
        raise TransportError('HTTP '+str(exc.code)+': '+raw.decode(errors='replace')[:600],exc.code) from None
    events=[];payload=[];last=0
    def flush():
        if payload:
            raw=b'\n'.join(payload);payload.clear()
            if raw!=b'[DONE]':events.append(json.loads(raw))
    with response,(directory/'response.bin').open('wb') as out:
        for line in response:
            out.write(line)
            if not line.strip():flush()
            elif line.startswith(b'data:'):payload.append(line[5:].strip())
            if time.time()-last>5:
                out.flush();(directory/'stream_progress.json').write_text(json.dumps(dict(at=time.time(),events=len(events))))
                last=time.time()
        flush()
    result=interpret(config,events)
    if not result['usage'] or not result['model'] or not result['text']:
        raise TransportError('Missing model, usage, or final output; raw retained',200)
    return result
