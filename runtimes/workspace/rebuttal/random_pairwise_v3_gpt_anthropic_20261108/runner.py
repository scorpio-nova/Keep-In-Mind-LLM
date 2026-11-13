"""Bounded new judges; exact immutable V3.8.1 inputs and strict original validator."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from itertools import zip_longest
import argparse
import fcntl
import hashlib
import os
import random
import signal
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.judge_v37_20260911.protocol import validate, locate_evidence
from experiments.judge_v37_20260911.run import RateLimiter
from common import HERE, read, atomic, digest, credentials, verify
from transport import body_for, input_strings, stream


def run(name,limit=0,task_id=None):
    manifest=verify();config=manifest['judges'][name];dest=HERE/config['output_directory']
    lock=(dest/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if read(dest/'SERVICE_BLOCK.json',{}).get('paused_new_requests'):
        raise RuntimeError('Service/account block active; no automatic paid probe')
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    limiter=RateLimiter(stop,rpm=config['rpm'],tpm=3_000_000);key=credentials()[config['key_env']]
    state=dict(pid=os.getpid(),judge=name,model=config['model'],phase='running',at=time.time(),errors=[],
        configuration_sha256=manifest['configuration_sha256'],deadline=manifest['deadline'])
    def attempts(jid):return list((dest/'attempts'/jid).glob('*/request.json'))
    def execute(path):
        job=read(path);jid=job['id'];out=dest/'verdicts'/(jid+'.json')
        if out.exists():return 'already'
        assert job['prompt_sha256']==manifest['prompt_sha256']
        body=body_for(config,job);assert digest(input_strings(config,body))==job['input_sha256']
        reserved=len((job['system']+job['prompt']).encode())+33792
        assert reserved<3_000_000,'Preserve full input; reservation exceeds rate budget'
        for number in range(len(attempts(jid)),manifest['max_attempts_per_task_per_judge']):
            if stop.is_set() or time.time()>=manifest['deadline']:return 'deferred'
            limiter.acquire(reserved)
            if stop.is_set():return 'deferred'
            directory=dest/'attempts'/jid/str(time.time_ns());directory.mkdir(parents=True)
            atomic(directory/'request.json',body)
            audit=dict(task_id=jid,judge=name,attempt=number+1,at=time.time(),endpoint=config['endpoint'],
                input_sha256=job['input_sha256'],prompt_sha256=job['prompt_sha256'],request_sha256=digest(body),
                configuration_sha256=manifest['configuration_sha256'])
            try:
                result=stream(config,key,body,directory);audit['http_status']=200
                atomic(directory/'response.json',result['raw'])
                audit.update(response_model=result['model'],token_usage=result['usage'],finish_reason=result['finish'])
                if result['model'] not in config['accepted_returned_models']:
                    raise ValueError('Unexpected returned model '+str(result['model']))
                verdict=validate(result['text'],job['kind'])
                evidence={k:locate_evidence(verdict['leak'][k]['span'],job['turns'],k) for k in ['first_turn','following_turn']}
                evidence['revision']=locate_evidence(verdict['revision']['description'],job['turns'],'revision')
                audit.update(status='succeeded',elapsed_seconds=time.time()-audit['at'])
                audit['response_sha256']=hashlib.sha256((directory/'response.bin').read_bytes()).hexdigest()
                atomic(directory/'audit.json',audit)
                atomic(out,dict(task_id=jid,kind=job['kind'],model=job['model'],regime=job['regime'],timestamp=time.time(),
                    input_sha256=job['input_sha256'],prompt_sha256=job['prompt_sha256'],protocol_version=job['protocol_version'],
                    judge_model=config['model'],response_model=result['model'],provider=config['provider'],verdict=verdict,
                    evidence=evidence,token_usage=result['usage'],attempt_audit=str(directory/'audit.json'),
                    configuration_sha256=manifest['configuration_sha256']))
                return 'succeeded'
            except Exception as exc:
                code=getattr(exc,'status',audit.get('http_status'));message=str(exc)
                audit.update(status='failed',http_status=code,error_type=type(exc).__name__,error=message[:700],elapsed_seconds=time.time()-audit['at'])
                if (directory/'response.bin').exists():audit['response_sha256']=hashlib.sha256((directory/'response.bin').read_bytes()).hexdigest()
                atomic(directory/'audit.json',audit)
                quota=any(x in message.lower() for x in ['insufficient budget','insufficient balance','insufficient_quota','credit balance','quota exhausted'])
                if code in [400,401,402,403,404] or quota or 'Unexpected returned model' in message:
                    atomic(dest/'SERVICE_BLOCK.json',dict(at=time.time(),paused_new_requests=True,reason=message[:700],attempt_audit=str(directory/'audit.json')))
                    stop.set();raise RuntimeError(name+' service/account requires diagnosis; raw attempt retained') from None
                if code==429:limiter.backoff(min(90,10*2**number))
                if number+1==manifest['max_attempts_per_task_per_judge']:return 'unknown_exhausted'
                stop.wait(min(30,3*2**number))
        return 'unknown_exhausted'
    active={};done_count=0
    try:
        with ThreadPoolExecutor(max_workers=config['concurrency']) as pool:
            while (not stop.is_set() and time.time()<manifest['deadline']) or active:
                active_ids={p.stem for p in active.values()}
                paths=sorted((HERE/'inputs').glob('*.json'))
                pending=[p for p in paths if (not task_id or p.stem==task_id) and not (dest/'verdicts'/p.name).exists() and p.stem not in active_ids]
                ready=[p for p in pending if len(attempts(p.stem))<manifest['max_attempts_per_task_per_judge']]
                first=[p for p in ready if p.stem.startswith('s0_')];full=[p for p in ready if p.stem.startswith('episode_')]
                random.Random(20261108).shuffle(first);random.Random(20261108).shuffle(full)
                ready=[p for pair in zip_longest(first,full) for p in pair if p is not None]
                capacity=config['concurrency']-len(active)
                if limit:capacity=min(capacity,max(0,limit-done_count-len(active)))
                if stop.is_set() or time.time()>=manifest['deadline']:capacity=0
                for p in ready[:capacity]:active[pool.submit(execute,p)]=p
                state.update(at=time.time(),inputs=len(paths),verdicts=len(list((dest/'verdicts').glob('*.json'))),
                    active=[p.stem for p in active.values()],phase='running' if active else 'waiting_for_new_inputs',
                    exhausted_unknown=[p.stem for p in pending if len(attempts(p.stem))>=manifest['max_attempts_per_task_per_judge']])
                atomic(dest/'status.json',state)
                if not active:
                    if not ready or stop.is_set() or (limit and done_count>=limit):break
                    stop.wait(2);continue
                done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    path=active.pop(future)
                    try:done_count+=future.result() in ['succeeded','unknown_exhausted']
                    except Exception as exc:state['errors'].append(dict(task=path.stem,error=str(exc)));stop.set()
    finally:
        state.update(at=time.time(),active=[],phase='needs_diagnosis' if state['errors'] else 'bounded_run_finished')
        atomic(dest/'status.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('judge',choices=['gpt','anthropic']);p.add_argument('--limit',type=int,default=0);p.add_argument('--task');a=p.parse_args();run(a.judge,a.limit,a.task)
