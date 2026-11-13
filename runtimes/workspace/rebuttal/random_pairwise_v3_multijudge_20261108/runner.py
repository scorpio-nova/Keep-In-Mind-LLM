"""Bounded independent GLM/DeepSeek scoring of immutable MiMo judge inputs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import argparse
import fcntl
import hashlib
import os
import random
from itertools import zip_longest
import signal
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.judge_v37_20260911.protocol import validate,locate_evidence
from experiments.judge_v37_20260911.run import RateLimiter
from transport import deepseek_stream
from common import HERE,ROOT,read,atomic,digest,credentials,verify


def body_for(config,job):
    body=dict(model=config['model'],max_tokens=config['max_tokens'],
        messages=[dict(role='system',content=job['system']),dict(role='user',content=job['prompt'])],
        thinking=config['thinking'],stream=config.get('stream',False))
    for key in ['temperature','reasoning_effort','response_format']:
        if key in config:body[key]=config[key]
    if body['stream']:body['stream_options']={'include_usage':True}
    if 'do_sample' in config:body['do_sample']=config['do_sample']
    assert digest([body['messages'][0]['content'],body['messages'][1]['content']])==job['input_sha256']
    return body


def deepseek_quota_error(error):
    return 'insufficient budget' in str(error).lower()


def run(name,limit=0):
    import httpx
    manifest=verify();config=manifest['judges'][name];dest=HERE/config.get('output_directory',name)
    lock=(dest/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if read(HERE/(name.upper()+'_QUOTA_BLOCK.json'),{}).get('paused_new_requests'):
        raise RuntimeError(name+' account quota block active; no new requests permitted')
    values=credentials();key=values[config['key_env']]
    base=config['base_url'].rstrip('/');endpoint=base+'/chat/completions'
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    limiter=RateLimiter(stop,rpm=config['rpm'],tpm=3_000_000)
    http=httpx.Client(timeout=httpx.Timeout(1800,connect=30),trust_env=False)
    state=dict(pid=os.getpid(),judge=name,model=config['model'],phase='running',at=time.time(),deadline=manifest['deadline'],
        configuration_sha256=manifest['configuration_sha256'],concurrency=config['concurrency'],errors=[])
    active={};completed_this_run=0
    excluded=set(manifest.get('transport_amendment',{}).get('excluded_unsent_request_files',[]))
    def attempts(jid):return [p for p in (dest/'attempts'/jid).glob('*/request.json') if str(p.relative_to(HERE)) not in excluded]
    def execute(path):
        job=read(path);jid=job['id'];out=dest/'verdicts'/(jid+'.json')
        if out.exists():return 'already'
        assert job['prompt_sha256']==manifest['prompt_sha256'] and digest([job['system'],job['prompt']])==job['input_sha256']
        body=body_for(config,job);reserved=len((job['system']+job['prompt']).encode())+33792
        if reserved>=3_000_000:raise RuntimeError('Input exceeds conservative token reservation, preserve original input')
        for number in range(len(attempts(jid)),manifest['max_attempts_per_task_per_judge']):
            if stop.is_set() or time.time()>=manifest['deadline']:return 'deferred'
            ident=str(time.time_ns());directory=dest/'attempts'/jid/ident;directory.mkdir(parents=True)
            atomic(directory/'request.json',body)
            audit=dict(task_id=jid,judge=name,judge_model=config['model'],attempt=number+1,at=time.time(),
                input_sha256=job['input_sha256'],prompt_sha256=job['prompt_sha256'],request_sha256=digest(body),
                endpoint=endpoint,configuration_sha256=manifest['configuration_sha256'])
            started=time.time()
            try:
                limiter.acquire(reserved)
                if name=='deepseek':
                    code,raw=deepseek_stream(endpoint,key,body,directory);audit['http_status']=code
                    audit['response_sha256']=hashlib.sha256((directory/'response.bin').read_bytes()).hexdigest()
                    if code>=400:raise RuntimeError('Routed DeepSeek HTTP '+str(code))
                else:
                    response=http.post(endpoint,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},json=body)
                    audit['http_status']=response.status_code
                    (directory/'response.bin').write_bytes(response.content)
                    audit['response_sha256']=hashlib.sha256(response.content).hexdigest()
                    response.raise_for_status();raw=response.json()
                atomic(directory/'response.json',raw)
                audit.update(token_usage=raw.get('usage',{}),response_model=raw.get('model'))
                returned=raw.get('model','')
                if name=='glm' and returned!='glm-5.3':raise RuntimeError('Unexpected returned GLM model '+str(returned))
                if name=='deepseek' and not (returned.startswith('deepseek-v4.1-flash') or returned=='deepseek-flash'):
                    raise RuntimeError('Unexpected returned DeepSeek model '+str(returned))
                choice=raw['choices'][0];audit['finish_reason']=choice.get('finish_reason')
                if choice.get('finish_reason')!='stop':raise ValueError('Judge incomplete/truncated response')
                text=choice['message'].get('content') or '';audit['text']=text
                verdict=validate(text,job['kind'])
                evidence={k:locate_evidence(verdict['leak'][k]['span'],job['turns'],k) for k in ['first_turn','following_turn']}
                evidence['revision']=locate_evidence(verdict['revision']['description'],job['turns'],'revision')
                audit.update(status='succeeded',elapsed_seconds=time.time()-started);atomic(directory/'audit.json',audit)
                atomic(out,dict(task_id=jid,kind=job['kind'],model=job['model'],regime=job['regime'],timestamp=time.time(),
                    input_sha256=job['input_sha256'],prompt_sha256=job['prompt_sha256'],protocol_version=job['protocol_version'],
                    judge_model=config['model'],response_model=returned,provider=config['provider'],verdict=verdict,evidence=evidence,
                    token_usage=raw.get('usage',{}),attempt_audit=str(directory/'audit.json'),configuration_sha256=manifest['configuration_sha256']))
                return 'succeeded'
            except Exception as exc:
                audit.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:350],elapsed_seconds=time.time()-started)
                atomic(directory/'audit.json',audit)
                code=audit.get('http_status')
                if name=='deepseek' and deepseek_quota_error(exc):
                    atomic(HERE/'DEEPSEEK_QUOTA_BLOCK.json',dict(at=time.time(),paused_new_requests=True,
                        reason='BeeAPI DeepSeek insufficient budget; do not retry or reduce output budget',
                        latest_attempt_audit=str(directory/'audit.json'),existing_block=read(HERE/'DEEPSEEK_QUOTA_BLOCK.json')))
                    stop.set();raise RuntimeError('DeepSeek BeeAPI account budget insufficient; retained raw error, no automatic retry') from None
                if name=='glm' and code==429:
                    try:
                        import json
                        provider=json.loads((directory/'response.bin').read_text()).get('error',{})
                    except Exception:provider={}
                    if str(provider.get('code'))=='1113':
                        stop.set();raise RuntimeError('GLM official account1113: insufficient balance/resource package; do not treat as rate limit') from None
                if code in [400,401,402,403,404] or 'Unexpected returned' in str(exc):
                    stop.set();raise RuntimeError(f'{name} judge permanent/provider error: HTTP {code}; see preserved attempt') from None
                if code==429:limiter.backoff(min(90,10*2**number))
                if number+1==manifest['max_attempts_per_task_per_judge']:return 'unknown_exhausted'
                stop.wait(min(30,3*2**number))
        return 'unknown_exhausted'
    try:
        with ThreadPoolExecutor(max_workers=config['concurrency']) as pool:
            while (not stop.is_set() and time.time()<manifest['deadline']) or active:
                active_ids={p.stem for p in active.values()}
                pending=[p for p in sorted((HERE/'inputs').glob('*.json')) if not (dest/'verdicts'/p.name).exists() and p.stem not in active_ids]
                ready=[p for p in pending if len(attempts(p.stem))<manifest['max_attempts_per_task_per_judge']]
                first=[p for p in ready if p.stem.startswith('s0_')];full=[p for p in ready if p.stem.startswith('episode_')]
                random.Random(20261108).shuffle(first);random.Random(20261108).shuffle(full)
                ready=[p for pair in zip_longest(first,full) for p in pair if p is not None]
                capacity=config['concurrency']-len(active)
                if limit:capacity=min(capacity,max(0,limit-completed_this_run-len(active)))
                if stop.is_set() or time.time()>=manifest['deadline']:capacity=0
                for p in ready[:capacity]:active[pool.submit(execute,p)]=p
                state.update(at=time.time(),phase='running' if active else 'waiting_for_new_inputs',
                    inputs=len(list((HERE/'inputs').glob('*.json'))),verdicts=len(list((dest/'verdicts').glob('*.json'))),
                    exhausted_unknown=[p.stem for p in pending if len(attempts(p.stem))>=manifest['max_attempts_per_task_per_judge']],
                    active=[p.stem for p in active.values()]);atomic(dest/'status.json',state)
                if not active:
                    if stop.is_set() or time.time()>=manifest['deadline'] or (limit and completed_this_run>=limit):break
                    stop.wait(10);continue
                done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    path=active.pop(future)
                    try:result=future.result();completed_this_run+=result in ['succeeded','unknown_exhausted']
                    except Exception as exc:state['errors'].append(dict(task=path.stem,error=str(exc)));stop.set()
    finally:
        http.close();state.update(phase='needs_diagnosis' if state['errors'] else 'bounded_run_finished',at=time.time(),active=[])
        atomic(dest/'status.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('judge',choices=['glm','deepseek']);p.add_argument('--limit',type=int,default=0);a=p.parse_args();run(a.judge,a.limit)
