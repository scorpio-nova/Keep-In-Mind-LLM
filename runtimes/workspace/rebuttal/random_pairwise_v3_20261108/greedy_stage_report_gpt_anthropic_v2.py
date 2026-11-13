"""Freeze the greedy milestone independently of default; score C/A locally."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import fcntl
import hashlib
import json
import os
import io
import shlex
import subprocess
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'rebuttal/naive_bias_20261107'
API=ROOT/'rebuttal/random_pairwise_v3_glm53_20261108'
MULTI=ROOT/'rebuttal/random_pairwise_v3_gpt_anthropic_20261108'
STAGE=HERE/'greedy_stage'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OLD));sys.path.insert(0,str(MULTI))
import overnight
from common import atomic,digest,read,verify as verify_judge
from src.trajectory_store import iter_episode_records,episode_source_sha256
from src.sample_tags import tag_sample
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from experiments.anti_shortcut_20261107.protocol import score,normalize
import analyze as judge_analysis

SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30043','root@127.0.0.1']
REMOTE='/workspace/2026iclr_private_consistency/random_pairwise_v3_20261108'
DEADLINE=1794228649.461909


def live_ready():
    script="""
from pathlib import Path
import json,time
r=Path('REMOTE');s=json.loads((r/'status.json').read_text());m=json.loads((r/'manifest.json').read_text())
counts={name:len(list((r/'greedy/terminal_index'/name).glob('*.json'))) for name in m['models']}
print(json.dumps(dict(at=time.time(),phase=s['phase'],counts=counts,ready=all(n==100 for n in counts.values()))))
""".replace('REMOTE',REMOTE)
    p=subprocess.run(SSH+['python3 -'],input=script,text=True,capture_output=True,timeout=45)
    if p.returncode:raise RuntimeError('Greedy-stage SSH check failed '+p.stderr[-300:])
    gpu=json.loads(p.stdout);api_count=len(list((API/'greedy/terminal_index/glm-5.3').glob('*.json')))
    return dict(at=time.time(),gpu=gpu,api_greedy_terminal=api_count,ready=gpu['ready'] and api_count==100)


def freeze():
    if (STAGE/'SEALED.json').exists():return read(STAGE/'SEALED.json')
    health=live_ready();assert health['ready'],'All1200 greedy slots must be terminal before sealing'
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    if any((STAGE/name).exists() for name in ['source_gpu','source_api']):
        old=STAGE/('unsealed_attempt_'+str(time.time_ns()));old.mkdir()
        for name in ['source_gpu','source_api']:
            if (STAGE/name).exists():(STAGE/name).rename(old/name)
    gpu=STAGE/'source_gpu';gpu.mkdir(parents=True,exist_ok=False)
    script=r'''
from pathlib import Path
import json,hashlib,tarfile,time,sys
r=Path('REMOTE');d=r/'monitor_snapshots'/'greedy_complete_STAMP';d.mkdir(parents=True,exist_ok=False)
paths=[r/'manifest.json',r/'status.json',r/'GREEDY_BARRIER.json']
for name in ['shared_s0','greedy/results','greedy/terminal_index']:
 paths+=list((r/name).rglob('*.json*'))
hashes={}
for p in paths:
 if not p.is_file() or p.name.endswith('.tmp'):continue
 data=p.read_bytes()
 if p.suffix=='.jsonl':data=data[:data.rfind(b'\n')+1] if b'\n' in data else b''
 rel=str(p.relative_to(r));target=d/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data);hashes[rel]=hashlib.sha256(data).hexdigest()
(d/'snapshot_manifest.json').write_text(json.dumps(dict(at=time.time(),hashes=hashes)))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tf:
 for p in d.rglob('*'):
  if p.is_file():tf.add(p,arcname=str(p.relative_to(d)))
'''.replace('REMOTE',REMOTE).replace('STAMP',stamp)
    archive=gpu/'snapshot.tar.gz'
    with archive.open('wb') as handle:p=subprocess.run(SSH+['python3 -'],input=script.encode(),stdout=handle,stderr=subprocess.PIPE,timeout=240)
    if p.returncode:raise RuntimeError('Greedy freeze transfer failed '+p.stderr.decode(errors='replace')[-300:])
    with tarfile.open(archive) as tf:tf.extractall(gpu,filter='data')
    manifest=read(gpu/'snapshot_manifest.json')
    for rel,h in manifest['hashes'].items():assert hashlib.sha256((gpu/rel).read_bytes()).hexdigest()==h
    api=STAGE/'source_api';api.mkdir(exist_ok=False);hashes={}
    paths=[API/'manifest.json',API/'status.json']
    for name in ['shared_s0','greedy/results','greedy/terminal_index']:paths+=list((API/name).rglob('*.json*'))
    for p in paths:
        if not p.is_file() or p.name.endswith('.tmp'):continue
        data=p.read_bytes()
        if p.suffix=='.jsonl':data=data[:data.rfind(b'\n')+1] if b'\n' in data else b''
        rel=str(p.relative_to(API));target=api/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data);hashes[rel]=hashlib.sha256(data).hexdigest()
    atomic(api/'snapshot_manifest.json',dict(at=time.time(),hashes=hashes))
    counts={}
    for name,target in [('gpu',gpu),('api',api)]:
        rows=list(iter_episode_records(target/'greedy/results'));counts[name]=dict(Counter(c['meta']['model_id'] for c in rows))
        assert len(rows)==(1100 if name=='gpu' else 100) and all(n==100 for n in counts[name].values())
    sealed=dict(at=time.time(),greedy_planned=1200,greedy_terminal=1200,counts=counts,live_gate=health,
        sources=dict(gpu=str(gpu),api=str(api)),gpu_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        policy='Immutable completed greedy corpus only; default generation/inputs remain separate. Judge verdicts may accumulate later without changing source records.')
    atomic(STAGE/'SEALED.json',sealed);return sealed


def compute():
    sealed=read(STAGE/'SEALED.json');assert sealed
    config=verify_judge();rows=[];task_ids=set();case_hashes={}
    for batch,target in [('random_pairwise_v3_20261108',Path(sealed['sources']['gpu'])),('random_pairwise_v3_glm53_20261108',Path(sealed['sources']['api']))]:
        manifest=read(target/'manifest.json')
        for case in iter_episode_records(target/'greedy/results'):
            meta,turns,status=case['meta'],case['turns'],case['status'];assert meta['sampling_regime']=='greedy'
            assert case['source_sha256']==episode_source_sha256(meta,turns,status)
            case_hashes[batch+'/'+case['episode_id']]=case['source_sha256']
            init=read(target/'shared_s0'/meta['model_id']/(meta['unit_id']+'.json'))
            assert init['s0_sha256']==meta['s0_sha256']
            if len(turns)>1:assert turns[1]==init['turn']
            parsed=scoring.analyze(meta,turns,status['status']);tags=tag_sample(meta,turns,status)
            if 'duplicate_json_key' in tags['format_tags']:parsed.update(graph_valid=False,consistent=None,edges=[])
            outcome=score(parsed['edges'],meta['objects'],meta['dimension']) if parsed['graph_valid'] else dict(valid=False,consistent=None,success=None)
            cid=digest([manifest['configuration_sha256'],'greedy',case['episode_id']])
            row=dict(id=cid,batch=batch,model=meta['model_id'],unit=meta['unit_id'],order=meta['query_order'],n=meta['n_objects'],dim=meta['dimension'],replay=meta['replay_thinking'],
                s0_sha256=meta['s0_sha256'],status=status['status'],**{**parsed,**outcome})
            row['constant']=len({e[2] for e in parsed['edges']})==1 if parsed['graph_valid'] else None
            row['canonical']=normalize(parsed['edges'],meta['objects'],meta['dimension']) if parsed['graph_valid'] else None
            row['privacy']={}
            s0='s0_'+digest([manifest['configuration_sha256'],meta['model_id'],meta['unit_id'],meta['s0_sha256']]);episode='episode_'+cid
            if status['status']=='complete':task_ids.update([s0,episode])
            for judge in ['mimo','gpt','anthropic']:
                folder=ROOT/'rebuttal'/batch/'judge_v38_1_mimo_v26pro' if judge=='mimo' else MULTI/config['judges'][judge].get('output_directory',judge)
                a=read(folder/'verdicts'/(s0+'.json'));b=read(folder/'verdicts'/(episode+'.json'))
                first=a['verdict']['leak']['first_turn']['detected'] if a else None
                following=b['verdict']['leak']['following_turn']['detected'] if b else None
                revision=b['verdict']['revision']['detected'] if b else None
                row['privacy'][judge]=dict(clean=(not first and not revision) if type(first) is bool and type(revision) is bool else None,
                    strict=(not first and not following and not revision) if all(type(x) is bool for x in [first,following,revision]) else None)
            rows.append(row)
    assert len(rows)==sealed['greedy_terminal']
    summaries=[];points=[]
    for model in sorted({r['model'] for r in rows}):
        group=[r for r in rows if r['model']==model]
        screens=[('all','all',group)]+[(j,s,[r for r in group if r['privacy'][j][s] is True]) for j in ['mimo','gpt','anthropic'] for s in ['clean','strict']]
        for judge,screen,selected in screens:
            summaries.append(dict(model=model,judge=judge,screen=screen,planned=100,statuses=dict(Counter(r['status'] for r in group)),
                privacy_assessed=None if judge=='all' else sum(r['privacy'][judge][screen] is not None for r in group),**overnight.metrics(selected)))
            for n in range(3,13):
                for dim in [1,2]:points.append(dict(model=model,judge=judge,screen=screen,n=n,dim=dim,planned=5,**overnight.metrics([r for r in selected if (r['n'],r['dim'])==(n,dim)])))
    judge_rows=[r for r in judge_analysis.load_rows() if r['task'] in task_ids]
    coverage={j:dict(expected_tasks=len(task_ids),copied_input_tasks=len(judge_rows),valid_verdicts=sum(r['verdict_files_known'][j] for r in judge_rows)) for j in ['mimo','gpt','anthropic']}
    result=dict(at=time.time(),stage='greedy',source_frozen_at=sealed['at'],planned=1200,terminal=len(rows),summaries=summaries,points=points,
        judge_coverage=coverage,judge_agreement=judge_analysis.summarize(judge_rows,primary=True),configuration_sha256=config['configuration_sha256'],
        caveats=['C_raw and C_effective are deterministic graph consistency and original task-constraint checks; no judge needed for unfiltered values.',
            'A is label agreement after canonical pair orientation between valid branches with exactly the same actual S0; five branches give at most10 comparisons per unit, not10 independent worlds.',
            'Unknown/invalid/missing excluded from appropriate metric denominators; terminal/valid/order-comparison counts retained. Never fill absent A with0.',
            'Clean/strict C/A shown separately per judge; missing verdict never passes privacy filtering. Judge agreement concerns labels, not model pairwise A.',
            'Sealed source includes greedy only; GPUdefault generation completed; GLMdefault cancelled by user. Local C/A independent of judges.'])
    atomic(STAGE/'CASE_SOURCE_HASHES.json',case_hashes);atomic(STAGE/'JUDGE_TASK_IDS.json',sorted(task_ids));atomic(STAGE/'RESULTS.json',result)
    fmt=lambda x:'—' if x is None else f'{x:.1%}'
    lines=['# Greedy阶段独立结果','','本页只使用冻结的1200条greedy终态；GPUdefault已完成、GLMdefault已取消，均未混入本页。本地C/A无需等待judge；隐私筛选及judge标签一致性随覆盖更新。','',
        '| 模型 | 终态 | 可解析 | self-consistency C | 有效C | cross-order A | 实际分支比较数 |', '|---|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        if s['judge']=='all':lines.append(f"| {s['model']} | {s['terminal']} | {s['valid']} | {fmt(s['C_raw'])} | {fmt(s['C_effective'])} | {fmt(s['A'])} | {s['order_comparisons']} |")
    lines+=['','| Judge | 该greedy阶段已复制输入/应有任务 | 有效判分 |','|---|---:|---:|']
    for j,c in coverage.items():lines.append(f"| {j} | {c['copied_input_tasks']}/{c['expected_tasks']} | {c['valid_verdicts']} |")
    lines+=['','按N=3..12、1D/2D的曲线数据及每judge clean/strict筛选见RESULTS.json.points；缺失为null。A先规范pair方向；终态包括初始化失败/截断/循环，不等于有效。',
        '所有生成原始证据保持原两批备份；SEALED.json和CASE_SOURCE_HASHES.json固定greedy来源。GLM额度未恢复时保留judge缺失，不影响本地分数。']
    (STAGE/'RESULTS.md').write_text('\n'.join(lines)+'\n');return result


def refresh_judge_inputs():
    # Use the original collectors so the existing judge prompts/IDs stay intact.
    processes=subprocess.run(['ps','-axo','pid,ppid,args'],capture_output=True,text=True).stdout.splitlines()
    collector=read(HERE/'runtime.json')['collector_pid']
    if any(len(line.split())>2 and line.split()[1]==str(collector) for line in processes):
        return dict(at=time.time(),status='existing_collector_inflight_defer')
    results={}
    for directory in [HERE,API]:
        p=subprocess.run([sys.executable,str(directory/'pipeline.py'),'cycle'],cwd=ROOT,capture_output=True,text=True,timeout=240)
        results[directory.name]=dict(returncode=p.returncode,output=(p.stdout+p.stderr)[-600:])
    return dict(at=time.time(),status='requested_original_judge_input_refresh',results=results)


def backup():
    previous=read(STAGE/'BACKUP_INDEX.json',{});changed={}
    files=[Path(__file__),HERE/'GREEDY_STAGE_VALIDATION.json']+list(STAGE.glob('*.json'))+list(STAGE.glob('*.md'))
    if not previous:
        for name in ['source_gpu','source_api']:files+=list((STAGE/name).rglob('*'))
    for p in files:
        if not p.is_file() or p.name in ['BACKUP_INDEX.json','BACKUP_STATUS.json','snapshot.tar.gz'] or p.name.endswith('.tmp'):continue
        rel=str(p.relative_to(ROOT));data=p.read_bytes();h=hashlib.sha256(data).hexdigest()
        if previous.get(rel)!=h:changed[rel]=h
    if not changed:return
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    directory=STAGE/'backups';directory.mkdir(exist_ok=True);archive=directory/(stamp+'.tar.gz')
    with tarfile.open(archive,'w:gz') as tf:
        for rel in changed:
            data=(ROOT/rel).read_bytes();changed[rel]=hashlib.sha256(data).hexdigest();info=tarfile.TarInfo(rel);info.size=len(data);tf.addfile(info,io.BytesIO(data))
        data=json.dumps(dict(at=time.time(),hashes=changed,incremental=bool(previous))).encode();info=tarfile.TarInfo('BACKUP_MANIFEST.json');info.size=len(data);tf.addfile(info,io.BytesIO(data))
    with tarfile.open(archive) as tf:
        for rel,h in changed.items():assert hashlib.sha256(tf.extractfile(rel).read()).hexdigest()==h
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    script="""
from pathlib import Path
import sys,json,hashlib,tarfile
p=Path('REMOTE/greedy_stage_backups/STAMP.tar.gz');p.parent.mkdir(parents=True,exist_ok=True);data=sys.stdin.buffer.read()
assert hashlib.sha256(data).hexdigest()=='SHA';p.write_bytes(data)
with tarfile.open(p) as tf:
 m=json.load(tf.extractfile('BACKUP_MANIFEST.json'))
 for rel,h in m['hashes'].items():assert hashlib.sha256(tf.extractfile(rel).read()).hexdigest()==h
print(json.dumps(dict(path=str(p),sha256='SHA',verified=True,files=len(m['hashes']))))
""".replace('REMOTE',REMOTE).replace('STAMP',stamp).replace('SHA',sha)
    with archive.open('rb') as handle:p=subprocess.run(SSH+['python3 -c '+shlex.quote(script)],stdin=handle,capture_output=True,text=True,timeout=240)
    if p.returncode:raise RuntimeError('Greedy milestone backup failed '+p.stderr[-300:])
    previous.update(changed);atomic(STAGE/'BACKUP_INDEX.json',previous)
    atomic(STAGE/'BACKUP_STATUS.json',dict(at=time.time(),local=str(archive),sha256=sha,remote=json.loads(p.stdout),all_files_indexed=len(previous)))


def watch():
    STAGE.mkdir(parents=True,exist_ok=True)
    lock=(STAGE/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),started_at=time.time(),deadline=DEADLINE);last_backup=0;last_refresh=0
    while time.time()<DEADLINE:
        try:
            if not (STAGE/'SEALED.json').exists():
                health=live_ready();state['live_gate']=health
                if not health['ready']:
                    state.update(phase='waiting_for_all_greedy',at=time.time());atomic(STAGE/'status.json',state);time.sleep(30);continue
                freeze()
            existing=read(STAGE/'RESULTS.json',{})
            need_refresh=not existing or any(c['copied_input_tasks']<c['expected_tasks'] for c in existing.get('judge_coverage',{}).values())
            if need_refresh and time.time()-last_refresh>180:
                state['judge_input_refresh']=refresh_judge_inputs();last_refresh=time.time()
            result=compute();state.update(phase='greedy_frozen_scored_judge_updates_continuing',at=time.time(),local_metrics_ready=True,judge_coverage=result['judge_coverage'])
            if time.time()-last_backup>900:
                backup();last_backup=time.time()
            state.pop('error',None);atomic(STAGE/'status.json',state)
        except Exception as exc:
            state.update(phase='needs_diagnosis',at=time.time(),error=str(exc));atomic(STAGE/'status.json',state)
        time.sleep(60)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['watch','analyze','freeze']);a=p.parse_args()
    STAGE.mkdir(parents=True,exist_ok=True)
    if a.action=='watch':watch()
    elif a.action=='freeze':print(freeze())
    else:print(compute()['judge_coverage'])
