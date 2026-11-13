"""Snapshot, audit and score the frozen v2 run; separate from generation sources."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime
import argparse
import fcntl
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tarfile
import threading
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.analysis import parse_batched_relations
from src.sample_tags import tag_sample
from src.trajectory_store import episode_source_sha256, iter_episode_records
from experiments.anti_shortcut_20261107.protocol import score, normalize
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from experiments.judge_v37_20260911.protocol import validate, locate_evidence
from src.judge_prompts import build_prompt, VERSION, JUDGE_SYSTEM, TEMPLATE

HERE=Path(__file__).resolve().parent
REMOTE='/workspace/2026iclr_private_consistency/anti_shortcut_v2_20261107'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30043','root@127.0.0.1']
JUDGE=HERE/'v2_judge_v26pro_recovery32k'
TZ=ZoneInfo('Asia/Shanghai')


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def atomic(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


def collect():
    stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S')
    target=HERE/'v2_snapshots'/stamp;target.mkdir(parents=True,exist_ok=False)
    # Copy append-only shards to a stable snapshot before transfer. A concurrently
    # incomplete last JSONL line is excluded, never marked a model failure.
    script=r'''
from pathlib import Path
import hashlib,json,sys,time,tarfile
root=Path('REMOTE_PATH');stamp='STAMP_VALUE';dest=root/'monitor_snapshots'/stamp;dest.mkdir(parents=True)
paths=['manifest.json','pilot_status.json','deployment.json','logs/replay_check.log']
for arm in ['greedy','model_default']:
 for directory in ['results','initializations','units','workers','live_prefixes']:
  paths += [str(p.relative_to(root)) for p in (root/arm/directory).rglob('*.json*') if p.is_file() and not p.name.endswith('.tmp')]
hashes={}
for rel in paths:
 p=root/rel
 if not p.exists():continue
 data=p.read_bytes()
 if p.suffix=='.jsonl':data=data[:data.rfind(b'\n')+1] if b'\n' in data else b''
 q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data);hashes[rel]=hashlib.sha256(data).hexdigest()
(dest/'snapshot_manifest.json').write_text(json.dumps(dict(created_at=time.time(),hashes=hashes),indent=2))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tf:
 for p in dest.rglob('*'):
  if p.is_file():tf.add(p,arcname=str(p.relative_to(dest)))
'''.replace('REMOTE_PATH',REMOTE).replace('STAMP_VALUE',stamp)
    archive=target/'snapshot.tar.gz'
    with archive.open('wb') as f:
        r=subprocess.run(SSH+['python3 -'],input=script.encode(),stdout=f,stderr=subprocess.PIPE,timeout=180)
    if r.returncode:
        (target/'ssh_error.txt').write_bytes(r.stderr);raise RuntimeError('Snapshot SSH failed; see '+str(target/'ssh_error.txt'))
    with tarfile.open(archive) as tf:tf.extractall(target,filter='data')
    manifest=read(target/'snapshot_manifest.json')
    for rel,h in manifest['hashes'].items():
        assert hashlib.sha256((target/rel).read_bytes()).hexdigest()==h,rel
    atomic(HERE/'v2_snapshot_latest.json',dict(path=str(target),collected_at=time.time(),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(manifest['hashes'])))
    return target


def prepare(target):
    m=read(target/'manifest.json');prompt=read(ROOT/'experiments/anti_shortcut_v2_20261107/judge_prompt.json')
    assert VERSION==prompt['version']=='judge_v38_1'
    assert hashlib.sha256((JUDGE_SYSTEM+'\n\n'+TEMPLATE).encode()).hexdigest()==prompt['sha256']
    JUDGE.mkdir(exist_ok=True)
    rows=[];mapping={}
    for regime in m['sampling_regimes']:
        for r in iter_episode_records(target/regime/'results'):
            meta,turns,status=r['meta'],r['turns'],r['status']
            assert meta['configuration_sha256']==m['configuration_sha256']
            assert r['source_sha256']==episode_source_sha256(meta,turns,status)
            assert meta['sampling_regime']==regime
            scored=scoring.analyze(meta,turns,status['status'])
            tags=tag_sample(meta,turns,status)
            if 'duplicate_json_key' in tags['format_tags']:
                scored.update(graph_valid=False,consistent=None,edges=[])
            outcome=score(scored['edges'],meta['objects'],meta['dimension']) if scored['graph_valid'] else dict(valid=False,consistent=None,nontrivial=None,success=None)
            cid=digest([m['configuration_sha256'],regime,meta['episode_id']])
            row=dict(id=cid,model=meta['model_id'],regime=regime,unit=meta['unit_id'],replay=meta['replay_thinking'],
                     protocol=meta['query_protocol'],branch=meta['branch'],order=meta['query_order'],dim=meta['dimension'],n=meta['n_objects'],
                     status=status['status'],format_tags=tags['format_tags'],generation_tags=tags['generation_tags'],
                     source_sha256=r['source_sha256'],s0_sha256=meta['s0_sha256'],**{**scored,**outcome})
            if row['graph_valid']:
                row['canonical']=normalize(scored['edges'],meta['objects'],meta['dimension'])
                row['constant']=len({x[2] for x in scored['edges']})==1
            else:row['canonical']=None;row['constant']=None
            # tuple-key maps remain internal until metrics are computed.
            rows.append(row)
            visible=[{k:t.get(k) for k in ['role','content','thinking']} for t in turns]
            entry=dict(source_sha256=r['source_sha256'])
            mapping[cid]=entry
            if status['status']!='complete':entry['skip_reason']=status['status'];continue
            s0='s0_'+digest([m['configuration_sha256'],regime,meta['model_id'],meta['unit_id'],visible[:2]])
            entry.update(s0_task=s0,episode_task='episode_'+cid)
            for kind,jid,selected in [('s0',s0,visible[:2]),('episode',entry['episode_task'],visible)]:
                path=JUDGE/'inputs'/(jid+'.json')
                jm={k:meta[k] for k in ['model_id','scenario','dimension','n_objects','objects','language','initial_condition']}
                jm['branch']='initialization' if kind=='s0' else meta['branch']
                system,prompt_text=build_prompt(jm,selected)
                job=dict(id=jid,kind=kind,model=meta['model_id'],regime=regime,source_case=cid,
                         system=system,prompt=prompt_text,turns=selected,input_sha256=digest([system,prompt_text]),
                         prompt_sha256=prompt['sha256'],protocol_version=VERSION,configuration_sha256=m['configuration_sha256'])
                if path.exists():assert read(path)['input_sha256']==job['input_sha256']
                else:atomic(path,job)
    atomic(JUDGE/'mapping.json',mapping)
    sources=['rebuttal/naive_bias_20261107/overnight.py','src/judge_prompts.py','src/judge_client.py','src/runner.py',
             'experiments/judge_v37_20260911/protocol.py','src/sample_tags.py','src/response_json.py','src/analysis.py']
    evidence=dict(protocol_version=VERSION,prompt_sha256=prompt['sha256'],judge_model='mimo-v2.6-pro',temperature=0,max_tokens=32768,
                  selection='All generation-complete transcripts regardless of graph scores; shared S0-only without Reveal and full trajectory',
                  source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},configuration_sha256=m['configuration_sha256'])
    frozen=JUDGE/'manifest.json'
    if frozen.exists():assert read(frozen)==evidence,'Judge executable changed: make explicit amendment'
    else:
        atomic(frozen,evidence)
        for rel in sources:
            p=JUDGE/'executed_sources'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/rel).read_bytes())
    return m,rows,mapping


def average(values):
    return sum(values)/len(values) if values else None


def metrics(rows):
    valid=[r for r in rows if r['graph_valid']]
    pairs=[]
    clusters=defaultdict(list)
    for r in valid:clusters[(r['unit'],r['replay'])].append(r)
    for rr in clusters.values():
        for a,b in combinations(rr,2):
            if a['order']==b['order']:continue
            assert a['s0_sha256']==b['s0_sha256']
            left,right=a['canonical'],b['canonical'];assert left.keys()==right.keys()
            actual=sum(left[k]==right[k] for k in left)/len(left)
            p,q=Counter(left.values()),Counter(right.values())
            null=sum(p[k]*q[k] for k in p.keys()|q.keys())/len(left)**2
            pairs.append((actual,null))
    return dict(terminal=len(rows),valid=len(valid),s0_clusters=len({r['unit'] for r in valid}),
                constant_count=sum(r['constant'] for r in valid),R_constant=average([r['constant'] for r in valid]),
                C_raw_count=sum(r['consistent'] for r in valid),C_raw=average([r['consistent'] for r in valid]),
                C_effective_count=sum(bool(r['success']) for r in valid),C_effective=average([bool(r['success']) for r in valid]),
                order_comparisons=len(pairs),A=average([a for a,b in pairs]),A_bias=average([b for a,b in pairs]),D=average([a-b for a,b in pairs]))


def summarize(target,m,rows,mapping):
    summary=[];stratified=[];paired=[];coverage=[]
    for r in rows:
        entry=mapping[r['id']];s0=read(JUDGE/'verdicts'/(entry.get('s0_task','missing')+'.json'));ep=read(JUDGE/'verdicts'/(entry.get('episode_task','missing')+'.json'))
        first=s0['verdict']['leak']['first_turn']['detected'] if s0 else None
        following=ep['verdict']['leak']['following_turn']['detected'] if ep else None
        revision=ep['verdict']['revision']['detected'] if ep else None
        r.update(first_turn_leak=first,following_turn_leak=following,revision=revision)
        r['inclusive']=True  # Existing paper definition: no judge selection.
        r['clean']=None if first is None or revision is None else not first and not revision
        r['strict']=None if first is None or following is None or revision is None else not first and not following and not revision
    for model in m['models']:
        for regime in m['sampling_regimes']:
            rr=[r for r in rows if r['model']==model and r['regime']==regime]
            expected_pilot=(576 if len(m['arms'][model])==2 else 288) if model in m['pilot_models'] else 0
            coverage.append(dict(model=model,regime=regime,planned_pilot=expected_pilot,terminal=len(rr),
                                 statuses=dict(Counter(r['status'] for r in rr)),pairwise_valid=sum(r['graph_valid'] and r['branch']=='pairwise' for r in rr),
                                 complete_but_invalid=sum(r['status']=='complete' and not r['graph_valid'] for r in rr),
                                 terminal_units=len(list((target/regime/'units'/model).glob('*.json')))))
            for protocol in ['anti_shortcut_v1','lex_control']:
                scoped=[r for r in rr if r['protocol']==protocol and r['n']>=3]
                if not scoped:continue
                for screen in ['all','inclusive','clean','strict']:
                    selected=[r for r in scoped if screen=='all' or r[screen] is True]
                    item=dict(model=model,regime=regime,protocol=protocol,screen=screen,privacy_assessed=sum(r['strict'] is not None for r in scoped),**metrics(selected))
                    summary.append(item)
                for dim,n,replay in sorted({(r['dim'],r['n'],str(r['replay'])) for r in scoped}):
                    selected=[r for r in scoped if (r['dim'],r['n'],str(r['replay']))==(dim,n,replay)]
                    stratified.append(dict(model=model,regime=regime,protocol=protocol,dim=dim,n=n,replay=replay,**metrics(selected)))
            anti={(r['unit'],r['replay'],r['order']):r for r in rr if r['protocol']=='anti_shortcut_v1' and r['graph_valid']}
            lex={(r['unit'],r['replay'],r['order']):r for r in rr if r['protocol']=='lex_control' and r['graph_valid']}
            keys=anti.keys()&lex.keys()
            for key in keys:assert anti[key]['s0_sha256']==lex[key]['s0_sha256']
            if keys:
                paired.append(dict(model=model,regime=regime,matched_trajectories=len(keys),s0_clusters=len({k[0] for k in keys}),
                                   raw_C_anti=average([anti[k]['consistent'] for k in keys]),raw_C_lex=average([lex[k]['consistent'] for k in keys]),
                                   effective_C_anti=average([bool(anti[k]['success']) for k in keys]),effective_C_lex=average([bool(lex[k]['success']) for k in keys])))
    jobs=list((JUDGE/'inputs').glob('*.json'));verdicts=list((JUDGE/'verdicts').glob('*.json'))
    usage=Counter();attempt_count=0
    for p in (JUDGE/'attempts').rglob('*.json'):
        a=read(p)
        if a.get('token_usage'):
            usage.update(a['token_usage']);attempt_count+=1
    data=dict(updated_at=time.time(),snapshot=str(target),configuration_sha256=m['configuration_sha256'],coverage=coverage,summary=summary,stratified=stratified,
              matched_orientation_pairs=paired,judge=dict(version=VERSION,inputs=len(jobs),succeeded=len(verdicts),status=read(JUDGE/'status.json',{}),reported_token_usage=dict(usage),usage_attempts=attempt_count,actual_cost=None),
              caveats=['Interim coverage differs; no cross-model ranking or causal attribution from unmatched/historical batches.',
                       'N=2 excluded from primary metrics; unscorable/unknown kept separate; strict/inclusive assessed subsets may be incomplete.',
                       'Default arm compares the whole sampling preset, not only temperature. S0 is shared within each arm, not across decoding regimes.',
                       'No significance claim before S0-cluster intervals. Output-token usage is reported; prices/actual charges unverified.'])
    atomic(HERE/'INITIAL_RESULTS.json',data)
    label=lambda x:'—' if x is None else f'{100*x:.1f}%'
    text=[f'# 夜间初步结果（{datetime.now(TZ):%Y-%m-%d %H:%M:%S}，北京时间）','',
          '当前为冻结快照上的中期统计。终态不等于完整可评分；各模型覆盖进度不同，不能据此排名。', '',
          '| 模型 | 采样组 | 已结束S0/32 | 已终态轨迹/试跑计划 | 完整但格式无效 | 循环停止 |',
          '|---|---|---:|---:|---:|---:|']
    for c in coverage:
        if not c['terminal'] and not c['planned_pilot']:continue
        text.append(f"| {c['model']} | {c['regime']} | {c['terminal_units']}/32 | {c['terminal']}/{c['planned_pilot']} | {c['complete_but_invalid']} | {c['statuses'].get('output_dead_loop',0)} |")
    text+=['','三个约定指标（N≥3、新问法、尚未privacy筛选；失败样本保留在上表）：','',
           '| 模型 | 采样组 | 可评分分母 | 恒定回答R | 自洽C → 有效自洽C | 超出标签偏好的相同率D |','|---|---|---:|---:|---:|---:|']
    for s in summary:
        if s['protocol']=='anti_shortcut_v1' and s['screen']=='all':
            text.append(f"| {s['model']} | {s['regime']} | {s['valid']} | {label(s['R_constant'])} | {label(s['C_raw'])} → {label(s['C_effective'])} | {label(s['D'])} |")
    text+=['',f'V3.8.1/MiMo-v2.6-Pro判分：已成功{len(verdicts)}/{len(jobs)}个已准备任务（含去重S0与全轨迹）；unknown未当作无泄漏。详见JSON中的inclusive/strict及分维度/N/replay统计。',
           '', '默认组改变整套采样配置，不能把组间差异全归因于temperature。新旧问法同S0匹配结果见INITIAL_RESULTS.json；未评估显著性。',
           '',f'原始快照：{target}。API原始响应和用量：v2_judge_v26pro/attempts；实际收费尚未核验。全量是否扩展及修复记录见OVERNIGHT_HANDOFF.md。']
    (HERE/'INITIAL_RESULTS.md').write_text('\n'.join(text)+'\n')
    return data


def judge_loop(deadline,concurrency,limit):
    import httpx
    from experiments.judge_v37_20260911.run import RateLimiter
    lock=(JUDGE/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=read(JUDGE/'manifest.json')
    for rel,h in frozen['source_hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
    values={}
    for line in (ROOT/'.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k,v=line.split('=',1);values[k.strip()]=v.strip().strip('\"\'')
    key=values.get('MIMO_API_KEY')
    if not key:raise RuntimeError('MIMO_API_KEY missing')
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    limiter=RateLimiter(stop,rpm=30,tpm=3_000_000)
    http=httpx.Client(timeout=httpx.Timeout(240,connect=30),trust_env=False)
    state=dict(status='running',pid=os.getpid(),started_at=time.time(),deadline=deadline,concurrency=concurrency,rpm=30,tpm=3_000_000,model='mimo-v2.6-pro',protocol=VERSION)
    done_this_run=0;errors=[]
    def execute(path):
        job=read(path);jid=job['id'];out=JUDGE/'verdicts'/(jid+'.json')
        if out.exists():return 'already'
        if digest([job['system'],job['prompt']])!=job['input_sha256']:raise RuntimeError('Judge input changed')
        reserved=len((job['system']+job['prompt']).encode())+33792
        if reserved>=3_000_000:raise RuntimeError('Judge input exceeds token reservation cap')
        body=dict(model='mimo-v2.6-pro',temperature=0,max_tokens=32768,system=job['system'],messages=[dict(role='user',content=job['prompt'])])
        for attempt in range(3):
            if stop.is_set() or time.time()>=deadline:return 'deferred'
            ident=f'{time.time_ns()}';record=dict(task_id=jid,input_sha256=job['input_sha256'],timestamp=time.time(),request_parameters={k:v for k,v in body.items() if k not in ['system','messages']})
            try:
                limiter.acquire(reserved)
                response=http.post('https://api.xiaomimimo.com/anthropic/v1/messages',headers={'Authorization':'Bearer '+key,'anthropic-version':'2023-06-01','content-type':'application/json'},json=body)
                record['http_status']=response.status_code
                if response.status_code>=400:
                    try:record['error_response']=response.json()
                    except ValueError:record['error_response']=response.text[:1000]
                response.raise_for_status();raw=response.json();record['raw_response']=raw
                usage=raw.get('usage',{});record['token_usage']=usage
                text='\n'.join(b.get('text','') for b in raw.get('content',[]) if b.get('type')=='text')
                record['text']=text
                if raw.get('stop_reason') in ['max_tokens','length']:raise ValueError('Judge output truncated')
                verdict=validate(text,job['kind'])
                evidence={k:locate_evidence(verdict['leak'][k]['span'],job['turns'],k) for k in ['first_turn','following_turn']}
                evidence['revision']=locate_evidence(verdict['revision']['description'],job['turns'],'revision')
                atomic(JUDGE/'attempts'/jid/(ident+'.json'),record)
                atomic(out,dict(task_id=jid,kind=job['kind'],model=job['model'],regime=job['regime'],timestamp=time.time(),
                               input_sha256=job['input_sha256'],prompt_sha256=job['prompt_sha256'],protocol_version=VERSION,judge_model='mimo-v2.6-pro',verdict=verdict,evidence=evidence,token_usage=usage))
                return 'succeeded'
            except Exception as e:
                code=record.get('http_status');record.update(error_type=type(e).__name__,error=str(e)[:200])
                # HTTP errors can include response bodies; do not store headers or credentials.
                atomic(JUDGE/'attempts'/jid/(ident+'.json'),record)
                proxy_transient=(code==400 and 'Connection prematurely closed BEFORE response' in str(record.get('error_response',{})))
                if code in [400,401,402,403,404] and not proxy_transient:stop.set();raise RuntimeError(f'Judge HTTP {code}') from None
                if code==429:limiter.backoff(min(60,5*2**attempt))
                if attempt==2:return 'failed'
                stop.wait(min(30,3*2**attempt))
        return 'failed'
    # Across process restarts, schema/transport exhaustion remains exhausted.
    failed={d.name for d in (JUDGE/'attempts').iterdir() if d.is_dir()
            and len(list(d.glob('*.json')))>=3 and not (JUDGE/'verdicts'/(d.name+'.json')).exists()}
    active={}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while (not stop.is_set() and time.time()<deadline) or active:
            active_ids={p.stem for p in active.values()}
            ready=[p for p in sorted((JUDGE/'inputs').glob('*.json'))
                   if not (JUDGE/'verdicts'/p.name).exists() and p.stem not in failed|active_ids]
            random.Random(20261108).shuffle(ready)
            if limit:
                ready=[*([p for p in ready if p.stem.startswith('s0_')][:limit//2]),
                       *([p for p in ready if p.stem.startswith('episode_')][:limit-limit//2])]
            capacity=min(concurrency-len(active),max(0,limit-done_this_run-len(active)) if limit else concurrency)
            if stop.is_set() or time.time()>=deadline:capacity=0
            for path in ready[:capacity]:active[pool.submit(execute,path)]=path
            if not active:
                if stop.is_set() or time.time()>=deadline or (limit and done_this_run>=limit):break
                state.update(status='waiting_for_new_inputs',updated_at=time.time(),active=[],succeeded=len(list((JUDGE/'verdicts').glob('*.json'))),prepared=len(list((JUDGE/'inputs').glob('*.json'))),errors=errors[-10:])
                atomic(JUDGE/'status.json',state);stop.wait(30);continue
            state.update(status='running',updated_at=time.time(),active=[p.stem for p in active.values()])
            atomic(JUDGE/'status.json',state)
            completed,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in completed:
                path=active.pop(future)
                try:
                    result=future.result();done_this_run+=result=='succeeded'
                    if result=='failed':failed.add(path.stem)
                except Exception as e:
                    errors.append(dict(task=path.stem,error=str(e)[:200]));failed.add(path.stem);stop.set()
            state.update(updated_at=time.time(),succeeded=len(list((JUDGE/'verdicts').glob('*.json'))),prepared=len(list((JUDGE/'inputs').glob('*.json'))),failed_this_run=sorted(failed),errors=errors[-10:])
            atomic(JUDGE/'status.json',state)
    http.close();state.update(status='failed' if errors else 'bounded_run_finished',updated_at=time.time(),active=[])
    atomic(JUDGE/'status.json',state)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['cycle','analyze','judge']);ap.add_argument('--concurrency',type=int,default=6);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--deadline',type=float)
    args=ap.parse_args()
    if args.action=='judge':
        assert args.deadline is not None;judge_loop(args.deadline,args.concurrency,args.limit);return
    target=collect() if args.action=='cycle' else Path(read(HERE/'v2_snapshot_latest.json')['path'])
    m,rows,mapping=prepare(target);result=summarize(target,m,rows,mapping)
    print(json.dumps(dict(snapshot=str(target),terminal=sum(c['terminal'] for c in result['coverage']),judge=result['judge'],coverage=result['coverage']),ensure_ascii=False))


if __name__=='__main__':main()
