"""Independent v3 snapshot, deterministic analysis and frozen V3.8.1 judging."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'rebuttal/naive_bias_20261107'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OLD))
import overnight as common
import judge_recovery32k as judge
from src.trajectory_store import iter_episode_records,episode_source_sha256
from src.sample_tags import tag_sample
from src.judge_prompts import build_prompt,VERSION,JUDGE_SYSTEM,TEMPLATE
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from experiments.anti_shortcut_20261107.protocol import score,normalize

REMOTE='/workspace/2026iclr_private_consistency/random_pairwise_v3_20261108'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30043','root@127.0.0.1']
JUDGE=HERE/'judge_v38_1_mimo_v26pro'


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def atomic(p,x):common.atomic(p,x)
def digest(x):return common.digest(x)


def collect():
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    target=HERE/'snapshots'/stamp;target.mkdir(parents=True,exist_ok=False)
    script=r'''
from pathlib import Path
import hashlib,json,sys,time,tarfile
r=Path('REMOTE');dest=r/'monitor_snapshots'/'STAMP';dest.mkdir(parents=True)
paths=[r/'manifest.json',r/'status.json',r/'GREEDY_BARRIER.json',r/'V2_TO_V3_HANDOFF.json']
for dirname in ['shared_s0','greedy/results','greedy/terminal_index','greedy/workers','greedy/live_prefixes','model_default/results','model_default/terminal_index','model_default/workers','model_default/live_prefixes']:
 paths += list((r/dirname).rglob('*.json*'))
hashes={}
for p in paths:
 if not p.is_file() or p.name.endswith('.tmp'):continue
 data=p.read_bytes()
 if p.suffix=='.jsonl':data=data[:data.rfind(b'\n')+1] if b'\n' in data else b''
 rel=str(p.relative_to(r));q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data);hashes[rel]=hashlib.sha256(data).hexdigest()
(dest/'snapshot_manifest.json').write_text(json.dumps({'created_at':time.time(),'hashes':hashes},indent=2))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tf:
 for p in dest.rglob('*'):
  if p.is_file():tf.add(p,arcname=str(p.relative_to(dest)))
'''.replace('REMOTE',REMOTE).replace('STAMP',stamp)
    archive=target/'snapshot.tar.gz'
    with archive.open('wb') as f:r=subprocess.run(SSH+['python3 -'],input=script.encode(),stdout=f,stderr=subprocess.PIPE,timeout=180)
    if r.returncode:
        (target/'ssh_error.txt').write_bytes(r.stderr);raise RuntimeError('V3 snapshot SSH failed')
    with tarfile.open(archive) as tf:tf.extractall(target,filter='data')
    snap=read(target/'snapshot_manifest.json')
    for rel,sha in snap['hashes'].items():assert hashlib.sha256((target/rel).read_bytes()).hexdigest()==sha,rel
    atomic(HERE/'snapshot_latest.json',dict(path=str(target),collected_at=time.time(),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
    return target


def freeze_judge(m):
    JUDGE.mkdir(exist_ok=True)
    for d in ['inputs','attempts','verdicts']:(JUDGE/d).mkdir(exist_ok=True)
    sources=[Path(__file__),OLD/'judge_recovery32k.py',ROOT/'src/judge_prompts.py',ROOT/'src/response_json.py',
             ROOT/'src/sample_tags.py',ROOT/'src/analysis.py',ROOT/'experiments/judge_v37_20260911/protocol.py']
    spec=dict(protocol_version=VERSION,judge_model='mimo-v2.6-pro',max_tokens=32768,temperature=0,
              prompt_sha256=hashlib.sha256((JUDGE_SYSTEM+'\n\n'+TEMPLATE).encode()).hexdigest(),
              configuration_sha256=m['configuration_sha256'],
              executor='Existing frozen judge_recovery32k.judge_loop bound to this independent directory; new inputs, attempts and usage never mixed with v2.',
              source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    p=JUDGE/'manifest.json'
    if p.exists():assert read(p)==spec,'V3 judge source changed: version before resuming'
    else:atomic(p,spec)


def prepare(target):
    m=read(target/'manifest.json');freeze_judge(m);rows=[];s0_identity={};mapping={}
    for regime in m['sampling_regimes']:
        for case in iter_episode_records(target/regime/'results'):
            meta,turns,status=case['meta'],case['turns'],case['status'];assert meta['configuration_sha256']==m['configuration_sha256']
            assert case['source_sha256']==episode_source_sha256(meta,turns,status)
            assert meta['language']=='en' and meta['initial_condition']=='FREE_FORM_THEN_READY' and meta['query_protocol']=='random_pairwise_v3'
            key=(meta['model_id'],meta['unit_id']);s0_identity.setdefault(key,meta['s0_sha256']);assert s0_identity[key]==meta['s0_sha256']
            if len(turns)>1:
                init=read(target/'shared_s0'/meta['model_id']/(meta['unit_id']+'.json'))
                assert init['s0_sha256']==meta['s0_sha256'] and turns[1]==init['turn']
            scored=scoring.analyze(meta,turns,status['status']);tags=tag_sample(meta,turns,status)
            if 'duplicate_json_key' in tags['format_tags']:scored.update(graph_valid=False,consistent=None,edges=[])
            outcome=score(scored['edges'],meta['objects'],meta['dimension']) if scored['graph_valid'] else dict(valid=False,consistent=None,success=None)
            cid=digest([m['configuration_sha256'],regime,case['episode_id']]);row=dict(id=cid,model=meta['model_id'],regime=regime,
                unit=meta['unit_id'],order=meta['query_order'],replay=meta['replay_thinking'],dim=meta['dimension'],n=meta['n_objects'],
                s0_sha256=meta['s0_sha256'],status=status['status'],**{**scored,**outcome})
            row['canonical']=normalize(scored['edges'],meta['objects'],meta['dimension']) if scored['graph_valid'] else None
            row['constant']=len({e[2] for e in scored['edges']})==1 if scored['graph_valid'] else None
            entry={};mapping[cid]=entry
            if status['status']=='complete':
                visible=[{k:t.get(k) for k in ['role','content','thinking']} for t in turns]
                s0='s0_'+digest([m['configuration_sha256'],meta['model_id'],meta['unit_id'],meta['s0_sha256']])
                entry.update(s0_task=s0,episode_task='episode_'+cid)
                for kind,task,selected in [('s0',s0,visible[:2]),('episode',entry['episode_task'],visible)]:
                    jm={k:meta[k] for k in ['model_id','scenario','dimension','n_objects','objects','language','initial_condition']}
                    jm['branch']='initialization' if kind=='s0' else 'pairwise';system,prompt=build_prompt(jm,selected)
                    job=dict(id=task,kind=kind,model=meta['model_id'],regime=regime,system=system,prompt=prompt,turns=selected,
                             input_sha256=digest([system,prompt]),prompt_sha256=m['judge']['prompt_sha256'],protocol_version=VERSION)
                    path=JUDGE/'inputs'/(task+'.json')
                    if path.exists():assert read(path)['input_sha256']==job['input_sha256']
                    else:atomic(path,job)
            first=read(JUDGE/'verdicts'/(entry.get('s0_task','missing')+'.json'))
            full=read(JUDGE/'verdicts'/(entry.get('episode_task','missing')+'.json'))
            a=first['verdict']['leak']['first_turn']['detected'] if first else None
            b=full['verdict']['leak']['following_turn']['detected'] if full else None
            c=full['verdict']['revision']['detected'] if full else None
            row['clean']=None if a is None or c is None else not a and not c
            row['strict']=None if a is None or b is None or c is None else not a and not b and not c
            rows.append(row)
    atomic(JUDGE/'mapping.json',mapping);return m,rows


def analyze(target):
    m,rows=prepare(target);coverage=[];points=[]
    for model in m['models']:
        for regime in m['sampling_regimes']:
            rr=[r for r in rows if (r['model'],r['regime'])==(model,regime)]
            coverage.append(dict(model=model,regime=regime,planned=100,terminal=len(rr),statuses=dict(Counter(r['status'] for r in rr)),valid=sum(r['graph_valid'] for r in rr)))
            for n in range(3,13):
                for dim in [1,2]:
                    scope=[r for r in rr if (r['n'],r['dim'])==(n,dim)]
                    for screen in ['all','clean','strict']:
                        selected=scope if screen=='all' else [r for r in scope if r[screen] is True]
                        points.append(dict(model=model,regime=regime,n=n,dim=dim,screen=screen,planned=5,
                                           privacy_assessed=sum(r['strict'] is not None for r in scope),**common.metrics(selected)))
    result=dict(updated_at=time.time(),snapshot=str(target),configuration_sha256=m['configuration_sha256'],
                planned=2200,terminal=len(rows),unrecorded=2200-len(rows),coverage=coverage,points=points,
                judge=dict(backend='mimo-v2.6-pro',protocol=VERSION,inputs=len(list((JUDGE/'inputs').glob('*.json'))),
                           valid_verdicts=len(list((JUDGE/'verdicts').glob('*.json'))),status=read(JUDGE/'status.json',{})),
                caveats=['Each N/dimension has one actual S0 and five random branches; order-pairs are not independent initializations.',
                         'All100 greedy trajectories per model finish before global default phase. Failures retained; unknown never passes privacy filters.',
                         'Pure random orientation may allow constant labels to obtain raw C on small-N question sets; effective C and negative controls retained.'])
    atomic(HERE/'INITIAL_RESULTS.json',result)
    lines=['# 固定S0 / random pair 新批次','',f'计划2200主轨迹；已终态{len(rows)}，未记录{2200-len(rows)}。每模型greedy100/default100；原截止不变。','',
           '| 模型 | 采样 | 终态/100 | 可解析 | 状态分类 |','|---|---|---:|---:|---|']
    for c in coverage:lines.append(f"| {c['model']} | {c['regime']} | {c['terminal']}/100 | {c['valid']} | {json.dumps(c['statuses'])} |")
    lines+=['',f"V3.8.1/MiMo-v2.6-Pro有效判分{result['judge']['valid_verdicts']}/{result['judge']['inputs']}任务（含跨采样共享去重S0）；分N/维度、raw/effective C、A及privacy筛选见JSON。",'',
            '相同模型/N/维度的五条随机轨迹及两采样组逐字复用greedy生成的S0（含thinking）；不同模型不共用模型输出。A已规范化pair朝向。不是五个独立世界，最多十对随机分支。', '',str(target)]
    (HERE/'INITIAL_RESULTS.md').write_text('\n'.join(lines)+'\n');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cycle','analyze','judge','watch']);args=p.parse_args()
    deadline=1794228649.461909
    if args.action=='judge':
        assert (JUDGE/'manifest.json').exists();judge.JUDGE=JUDGE;judge.judge_loop(deadline,12,0);return
    if args.action=='watch':
        import fcntl
        lock=(HERE/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<deadline:
            try:
                result=analyze(collect());atomic(HERE/'collector_status.json',dict(pid=os.getpid(),updated_at=time.time(),status='running',terminal=result['terminal']))
            except Exception as exc:atomic(HERE/'collector_status.json',dict(pid=os.getpid(),updated_at=time.time(),status='retry_pending',error=str(exc)[:1000]))
            end=min(deadline,time.time()+1200)
            while time.time()<end:time.sleep(min(10,max(.1,end-time.time())))
        return
    target=collect() if args.action=='cycle' else Path(read(HERE/'snapshot_latest.json')['path'])
    out=analyze(target);print(json.dumps(dict(snapshot=str(target),terminal=out['terminal'],judge=out['judge']['valid_verdicts'],prepared=out['judge']['inputs'])))


if __name__=='__main__':main()
