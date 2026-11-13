"""Fill released GPUs with at most one replica of each unfinished large model."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import time

ROOT=Path('/workspace/2026iclr_private_consistency/random_pairwise_selective_cyclic_20261110')
RUN=ROOT/'strong';OP=ROOT/'operations/v0004_strong_replicas'
PYTHON=ROOT.parent/'llm-private-consistency/.runtime/qwen38/bin/python'


def read(p):return json.loads(p.read_text())
def atomic(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False
def count(model):return len(list((RUN/'greedy/results'/model).glob('*.json')))
def available_unit(model,m):
    for u in m['units']:
        if all((RUN/'greedy/results'/model/(u['id']+'_'+b['name']+'.json')).exists()for b in u['branches']):continue
        p=RUN/'greedy/locks'/model/(u['id']+'.lock');p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a')as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            fcntl.flock(f,fcntl.LOCK_UN);return True
    return False


def main():
    lock=(OP/'guard.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=read(RUN/'manifest.json');launched={};end=time.time()+24*3600
    while time.time()<end:
        counts={key:count(key)for key in ['nanbeige33','qwen122']}
        atomic(OP/'STATUS.json',dict(pid=os.getpid(),at=time.time(),counts=counts,launched=launched))
        if all(n==12 for n in counts.values()):return
        mem={int(l.split(',')[0]):int(l.split(',')[1])for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()}
        reserved=set()
        for j in read(RUN/'LAUNCH.json')['jobs']:
            if alive(j['pid']):reserved.update(int(g)for g in j['gpus'].split(','))
        small=read(ROOT/'operations/v0003_multihost_greedy/STATUS.json')
        if small['phase']not in ['complete','complete_with_deferred']:
            for j in small.get('active',[]):reserved.update(j['gpus'])
        free=[g for g in range(8)if mem[g]<500 and g not in reserved]
        for model,width in [('nanbeige33',2),('qwen122',4)]:
            if model in launched or counts[model]==12 or len(free)<width or not available_unit(model,m):continue
            devices,free=free[:width],free[width:];name=model+'_greedy_selective_replica'
            cmd=[str(PYTHON),'-u',str(RUN/'worker.py'),'--root',str(RUN),'--model',model,'--regime','greedy','--worker',name]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,devices)),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME='/workspace/hf_cache',
                     TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
            p=subprocess.Popen(cmd,cwd=RUN,env=env,stdout=(RUN/'logs'/(name+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
            job=dict(model=model,gpus=','.join(map(str,devices)),pid=p.pid,command=cmd,started_at=time.time(),replica=True)
            launched[model]=job
            meta=read(RUN/'LAUNCH.json')
            if not(OP/'ORIGINAL_LAUNCH.json').exists():atomic(OP/'ORIGINAL_LAUNCH.json',meta)
            meta['jobs'].append(job);atomic(RUN/'LAUNCH.json',meta)
            atomic(OP/'STATUS.json',dict(pid=os.getpid(),at=time.time(),counts=counts,launched=launched))
        time.sleep(15)


if __name__=='__main__':main()
