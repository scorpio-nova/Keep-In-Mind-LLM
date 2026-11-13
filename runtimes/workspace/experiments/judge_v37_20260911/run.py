#!/usr/bin/env python3
"""Frozen v3.7 rejudge of retained dashboard data, with account-wide pacing."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.judge_v37_20260911.protocol import VERSION, JUDGE_SYSTEM, TEMPLATE, CHANNEL, build_prompt, build_s0_prompt_with_reveal, first_exchange, incomplete_reason, validate, locate_evidence
from src.runner import MimoRouterClient
from src.judge_client import load_claude_code_env, JUDGE_MODELS
from src.frozen_sources import verify_source_hashes

CASE = ROOT / 'visualization/cases'
RPM, TPM, CONCURRENCY = 100, 9_000_000, 90
SOURCE_PATHS = ['experiments/judge_v37_20260911/run.py', 'experiments/judge_v37_20260911/protocol.py',
                'src/judge_prompts.py', 'src/judge_client.py', 'src/frozen_sources.py',
                'src/runner.py', 'src/config.py']


def read(path): return json.loads(path.read_text())
def digest(value): return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def filehash(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
    tmp.replace(path)


def prepare():
    if (HERE / 'manifest.json').exists():
        m = read(HERE / 'manifest.json')
        verify_source_hashes(m['source_hashes'])
        return m
    output = read(CASE / 'data/index.json')
    disposition = read(ROOT / 'experiments/model_disposition.json')['models']
    excluded = {m for m, value in disposition.items() if value.get('future_judge') is False}
    rows = [r for r in output['records'] if r['model'] not in excluded]
    jobs, mapping, skips, per_model, per_series = {}, {}, Counter(), defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        d = read(CASE / 'data/cases' / (r['id'] + '.json'))
        series = r.get('series', r['model'])
        entry = dict(model=r['model'], series=series, cohort=r['cohort'], episode_id=r['episode_id'],
                     branch=r['branch'], generation_status=r['status'], source_case=r['id'])
        mapping[r['id']] = entry
        reason = incomplete_reason(d)
        if reason:
            entry['skip_reason'] = reason
            skips[reason] += 1
            per_series[series]['skipped'] += 1
            continue
        turns = [{k: t.get(k) for k in ('role', 'content', 'thinking')} for t in d['turns']]
        first = first_exchange(turns)
        shared = dict(model=r['model'], series=series, unit=r['unit'], dim=r['dim'], n=r['n'],
                      language=r['lang'], condition=r['condition'], first_exchange=first)
        s0_id = 's0_' + digest(shared)
        entry['s0_id'] = s0_id
        per_series[series]['eligible_trajectories'] += 1
        for kind, jid, selected in [('s0', s0_id, first), ('episode', 'episode_' + r['id'], turns)]:
            entry[kind + '_task'] = jid
            if jid in jobs:
                continue
            meta = {k: d['meta'][k] for k in ('model_id', 'scenario', 'dimension', 'n_objects', 'objects', 'language', 'initial_condition') if k in d['meta']}
            meta.update(branch='initialization' if kind == 's0' else r['branch'], episode_id=r['episode_id'])
            if kind == 's0' and r['branch'] == 'reveal':
                # For reveal branches, give S0 judge the reveal as reference context
                reveal_turns = [t for t in turns if t['role'] == 'assistant']
                reveal_content = reveal_turns[-1]['content'] if reveal_turns else ''
                system, prompt = build_s0_prompt_with_reveal(meta, selected, reveal_content)
            else:
                system, prompt = build_prompt(meta, selected)
            job = dict(id=jid, kind=kind, model=r['model'], series=series, cohort=r['cohort'], n=r['n'],
                       branch=r['branch'], s0_id=s0_id, source_case=r['id'], source_detail_sha256=filehash(CASE / 'data/cases' / (r['id']+'.json')),
                       meta=meta, turns=selected, system=system, prompt=prompt, input_sha256=digest([system, prompt]),
                       reserved_tokens=len((system + prompt).encode('utf-8')) + 8192 + 1024)
            assert job['reserved_tokens'] < TPM, 'Single input exceeds conservative token-per-minute reserve'
            atomic(HERE / 'inputs' / (jid + '.json'), job)
            jobs[jid] = {k: job[k] for k in ('id', 'kind', 'model', 'series', 'cohort', 'n', 'branch', 's0_id', 'source_case', 'input_sha256', 'reserved_tokens')}
            jobs[jid].update(status='pending', attempts=0)
            per_model[r['model']][kind] += 1
            per_series[series][kind] += 1
    manifest = dict(created_at=time.time(), protocol_version=VERSION, judge_model='mimo-v2.5-pro',
        prompt_sha256=hashlib.sha256((JUDGE_SYSTEM+'\n\n'+TEMPLATE).encode()).hexdigest(),
        endpoint_host='api.xiaomimimo.com', endpoint_path='/v1/messages', temperature_requested=0,
        thinking_requested=None, max_tokens=8192, channel=CHANNEL,
        concurrency=CONCURRENCY, requests_per_minute=RPM, tokens_per_minute=TPM,
        rate_limit_source='https://mimo.mi.com/docs/zh-CN/api/guidance/rate-limit',
        published_limits=dict(rpm=100,tpm=10_000_000,numeric_concurrency_limit=None),
        pacing_note='90% of published RPM and TPM. At most 90 in-flight requests is an operational cap, not a published concurrency entitlement. Retries share the limiter. Token reservations conservatively use UTF-8 bytes plus output budget and framing.',
        scope='All retained main-dashboard batches, including current and historical API batches; excluded models listed explicitly. Complete generation only, without filtering on graph validity, semantic relevance, consistency, or similarity.',
        excluded_models=sorted(excluded), retained_planned=len(rows), counts=dict(Counter(j['kind'] for j in jobs.values())),
        skipped=dict(skips), models=dict(per_model), series=dict(per_series),
        s0_policy='One first-turn assessment per model, batch, unit and identical first exchange. Full-episode first-turn answers are retained for audit; canonical first-turn statistics use only the shared S0 judgment. No S0 assessment is submitted solely for an incomplete trajectory.',
        episode_policy='All complete pairwise and Reveal branches; following-turn leak and revision use their full visible transcripts. First-turn leak is taken from the canonical S0 job, without future-turn contamination.',
        source_hashes={p:filehash(ROOT/p) for p in SOURCE_PATHS}, source_dashboard_sha256=filehash(CASE/'data/index.json'))
    atomic(HERE/'mapping.json',mapping); atomic(HERE/'index.json',jobs); atomic(HERE/'manifest.json',manifest)
    atomic(HERE/'prompt.json',dict(version=VERSION,system=JUDGE_SYSTEM,user_template=TEMPLATE))
    (HERE/'PROMPT.md').write_text('# Unified judge prompt: v3.7\n\n```text\n' + JUDGE_SYSTEM + '\n\n' + TEMPLATE + '\n```\n')
    atomic(HERE/'status.json',dict(status='prepared',total=len(jobs),counts={'pending':len(jobs)},updated_at=time.time()))
    print(json.dumps({k:manifest[k] for k in ('retained_planned','counts','skipped','models','series')},ensure_ascii=False),flush=True)
    return manifest


class RateLimiter:
    def __init__(self, stop, rpm=RPM, tpm=TPM):
        self.stop, self.rpm, self.tpm = stop, rpm, tpm
        self.lock = threading.Lock()
        self.events = deque()
        self.next_start = self.cooldown = 0.0
        self.requests = self.rate_errors = 0

    def acquire(self, reserved):
        while not self.stop.is_set():
            with self.lock:
                now = time.monotonic()
                while self.events and now-self.events[0][0] >= 60:
                    self.events.popleft()
                delay = max(0, self.next_start-now, self.cooldown-now)
                if sum(e[1] for e in self.events)+reserved > self.tpm:
                    delay = max(delay, self.events[0][0]+60-now)
                if delay <= 0:
                    self.events.append((now,reserved))
                    self.next_start = now+60/self.rpm
                    self.requests += 1
                    return
            self.stop.wait(min(max(delay,0.01),1))
        raise InterruptedError('Stopped before request')

    def backoff(self, seconds):
        with self.lock:
            self.rate_errors += 1
            self.cooldown = max(self.cooldown,time.monotonic()+seconds)


class PacedClient(MimoRouterClient):
    def __init__(self, limiter, stop):
        super().__init__(JUDGE_MODELS['mimo-v2.5-pro'])
        if urlparse(self.base_url).hostname != 'api.xiaomimimo.com':
            raise RuntimeError('Configured endpoint differs from authorized MiMo API')
        if not self.auth_token:
            raise RuntimeError('MiMo key not configured')
        import httpx
        self.http.close()
        self.http = httpx.Client(timeout=httpx.Timeout(240,pool=240),limits=httpx.Limits(max_connections=CONCURRENCY,max_keepalive_connections=CONCURRENCY))
        self.limiter, self.stop = limiter, stop

    def _post_with_retry(self, body, max_attempts=5, base_delay=2):
        import httpx
        reserved=len((body['system']+body['messages'][0]['content']).encode())+8192+1024
        for attempt in range(max_attempts):
            self.limiter.acquire(reserved)
            try:
                response=self.http.post(self.base_url+'/v1/messages',json=body,headers={
                    'Authorization':'Bearer '+self.auth_token,'anthropic-version':'2023-06-01','content-type':'application/json'})
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPStatusError,httpx.TransportError) as exc:
                status=getattr(getattr(exc,'response',None),'status_code',None)
                if status in {400,401,402,403,404}:
                    self.stop.set()
                    raise
                if status is not None and status != 429 and status < 500:
                    raise
                if attempt==max_attempts-1:
                    raise
                delay=base_delay*2**attempt+random.random()
                if status==429:
                    try: delay=max(delay,float(response.headers.get('retry-after','0')))
                    except ValueError: pass
                    self.limiter.backoff(delay)
                if self.stop.wait(delay): raise InterruptedError('Stopped during backoff')


def run(smoke=False):
    manifest=prepare();index=read(HERE/'index.json');stop=threading.Event()
    for row in index.values():
        p=HERE/'verdicts'/(row['id']+'.json')
        if p.exists():
            v=read(p);assert v['input_sha256']==row['input_sha256'] and v['prompt_sha256']==manifest['prompt_sha256']
            row.update(status='succeeded',completed_at=v['timestamp'])
        elif row['status']=='running': row['status']='pending'
    ready=[r for r in index.values() if r['status']=='pending']
    if not ready:
        return
    # Archived code proves provenance, but must not authorize new calls from changed code.
    verify_source_hashes(manifest.get('source_hashes', {}), allow_archive=False)
    # Deterministic interleaving provides early coverage of every batch and N.
    random.Random(370911).shuffle(ready)
    if smoke:
        selected={}
        for row in ready:
            key=(row['cohort'],row['kind'])
            selected.setdefault(key,row)
        n2=next((r for r in ready if r['kind']=='episode' and r['n']==2),None)
        reveal=next((r for r in ready if r['kind']=='episode' and r['branch']=='reveal'),None)
        ready=list({r['id']:r for r in [*selected.values(),n2,reveal] if r}.values())
    load_claude_code_env();limiter=RateLimiter(stop);client=PacedClient(limiter,stop)
    started=time.time();last_save=0;baseline=sum(r['status']=='succeeded' for r in index.values())
    active={};failure=None
    def handle_stop(*_): stop.set()
    signal.signal(signal.SIGTERM,handle_stop);signal.signal(signal.SIGINT,handle_stop)

    def save(final=False):
        nonlocal last_save
        now=time.time()
        if not final and now-last_save<10:return
        counts=dict(Counter(r['status'] for r in index.values()));succeeded=counts.get('succeeded',0)
        elapsed=now-started;rate=(succeeded-baseline)*60/max(elapsed,1)
        recent=sum(r['status']=='succeeded' and r.get('completed_at',0)>max(started,now-300) for r in index.values())
        rate5=recent*60/max(min(elapsed,300),1)
        remaining=len(index)-succeeded
        state='complete' if not remaining else 'failed' if failure else 'paused' if stop.is_set() else 'smoke_complete' if smoke and final else 'running'
        eta=remaining/max(min(RPM,rate5),0.01)*60 if rate5 and elapsed>=60 else None
        atomic(HERE/'index.json',index)
        atomic(HERE/'status.json',dict(status=state,pid=os.getpid(),started_at=started,updated_at=now,total=len(index),counts=counts,
            active=list(active.values()),concurrency=CONCURRENCY,rpm_limit=RPM,tpm_limit=TPM,
            http_requests_this_run=limiter.requests,rate_limit_retries=limiter.rate_errors,
            completed_per_minute=rate,completed_per_minute_recent=rate5,eta_seconds=eta,estimated_finish_at=now+eta if eta is not None else None,
            failure=failure,smoke=smoke,protocol_version=VERSION,prompt_sha256=manifest['prompt_sha256'],
            models={m:dict(Counter(r['status'] for r in index.values() if r['model']==m)) for m in manifest['models']}))
        last_save=now

    def execute(row):
        job=read(HERE/'inputs'/(row['id']+'.json'))
        assert digest([job['system'],job['prompt']])==row['input_sha256']
        turn=client.call([dict(role='user',content=job['prompt'])],job['system'])
        atomic(HERE/'attempts'/row['id']/(str(row['attempts'])+'.json'),dict(text=turn.content,thinking=turn.thinking,
            usage=turn.token_usage,stop_reason=(turn.raw_payload or {}).get('stop_reason'),timestamp=time.time()))
        if (turn.raw_payload or {}).get('stop_reason') in {'max_tokens','length'}:
            raise ValueError('Judge output truncated')
        verdict=validate(turn.content,row['kind'])
        evidence={k:locate_evidence(verdict['leak'][k]['span'],job['turns'],k) for k in ('first_turn','following_turn')}
        evidence['revision']=locate_evidence(verdict['revision']['description'],job['turns'],'revision')
        value=dict(task_id=row['id'],kind=row['kind'],judge_model='mimo-v2.5-pro',protocol_version=VERSION,
            prompt_sha256=manifest['prompt_sha256'],input_sha256=row['input_sha256'],timestamp=time.time(),
            verdict=verdict,evidence=evidence,token_usage=turn.token_usage,api_called=True)
        atomic(HERE/'verdicts'/(row['id']+'.json'),value)
        return value

    cursor=0
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures={}
        while cursor<len(ready) or futures:
            while not stop.is_set() and len(futures)<CONCURRENCY and cursor<len(ready):
                row=ready[cursor];cursor+=1;row['attempts']+=1;row['status']='running'
                active[row['id']]=dict(id=row['id'],model=row['model'],kind=row['kind'],started_at=time.time())
                futures[pool.submit(execute,row)]=row
            save()
            if not futures:break
            done,_=wait(futures,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                row=futures.pop(future);active.pop(row['id'],None)
                try:
                    value=future.result();row.update(status='succeeded',completed_at=value['timestamp'],token_usage=value['token_usage'])
                    row.pop('error_type',None);row.pop('http_status',None)
                except InterruptedError:
                    row['status']='pending';row['attempts']-=1
                except Exception as exc:
                    code=getattr(getattr(exc,'response',None),'status_code',None)
                    row.update(status='failed',error_type=type(exc).__name__,http_status=code)
                    if code in {400,401,402,403,404} or isinstance(exc,RuntimeError):
                        failure=dict(error_type=type(exc).__name__,http_status=code);stop.set()
                    elif row['attempts']<3:
                        row['status']='pending';ready.append(row)
                print(json.dumps({k:row.get(k) for k in ('id','model','kind','status','attempts','http_status')},ensure_ascii=False),flush=True)
            save()
    if any(r['status']=='failed' for r in index.values()):failure=failure or {'reason':'Bounded retries exhausted for some jobs'}
    save(True);client.http.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--batch-dir', type=Path, help='New batch directory; never overwrite a completed batch')
    parser.add_argument('--concurrency', type=int, default=CONCURRENCY)
    args=parser.parse_args()
    if args.concurrency < 1:
        parser.error('--concurrency must be positive')
    CONCURRENCY = args.concurrency
    if args.batch_dir:
        HERE = args.batch_dir.resolve()
        HERE.mkdir(parents=True, exist_ok=True)
    lock=(HERE/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.prepare:prepare()
    else:run(args.smoke)
