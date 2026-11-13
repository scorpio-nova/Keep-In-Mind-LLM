"""Exclusive, idle-gated two-replica GREEDY launcher. No automatic failure retries."""
from pathlib import Path
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from worker import read, atomic, verify

ROOT=Path(__file__).resolve().parent


def main():
    lock=(ROOT/'coordinator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(ROOT/'manifest.json');verify(manifest)
    assert manifest['sampling_regimes']==['greedy'] and manifest['planned_trajectories']==100
    assert read(ROOT/'preflight'/'PREFLIGHT.json')['passed']
    assert socket.gethostname()==manifest['target']['hostname'], 'Wrong host; CPU preparation machine forbidden'
    # A saved launch must be investigated, not blindly repeated after SSH loss.
    assert not (ROOT/'LAUNCH.json').exists(), 'Prior launch exists: inspect real PID, requests, results first'
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    rows=[tuple(map(int,x.split(','))) for x in memory.splitlines()]
    assert len(rows)==8 and all(used<256 for _,used in rows), 'All8 GPUs must be idle'
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert not processes, 'GPU compute process already present'
    atomic(ROOT/'GPU_IDLE_AT_LAUNCH.json',dict(at=time.time(),hostname=socket.gethostname(),memory=rows,processes=processes))
    jobs=[];children=[]
    for slot in range(2):
        worker=f'{socket.gethostname()}_qwen122_nonthinking_greedy_slot{slot}'
        gpus=manifest['slots'][f'replica{slot}']
        cmd=[sys.executable,'-u',str(ROOT/'worker.py'),'--root',str(ROOT),'--model','qwen122',
             '--regime','greedy','--worker',worker,'--worker-slot',str(slot),'--worker-slots','2']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 HF_HOME='/workspace/hf_cache',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',
                 PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
        (ROOT/'logs').mkdir(exist_ok=True)
        with (ROOT/'logs'/(worker+'.log')).open('a') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                   stderr=subprocess.STDOUT,start_new_session=True)
        job=dict(worker=worker,pid=child.pid,gpus=gpus,command=cmd,at=time.time(),worker_slot=slot)
        jobs.append(job);children.append(child)
        atomic(ROOT/'LAUNCH.json',dict(coordinator_pid=os.getpid(),hostname=socket.gethostname(),
            configuration_sha256=manifest['configuration_sha256'],jobs=jobs,planned=100,at=time.time()))
    while True:
        records=[read(p) for p in (ROOT/'greedy/results/qwen122').glob('*.json')]
        states={j['worker']:dict(pid=c.pid,exit_code=c.poll()) for j,c in zip(jobs,children)}
        status='running' if any(c.poll() is None for c in children) else 'generation_terminal' if len(records)==100 else 'needs_inspection'
        counts={}
        for record in records:counts[record['status']]=counts.get(record['status'],0)+1
        atomic(ROOT/'STATUS.json',dict(at=time.time(),status=status,terminal=len(records),planned=100,
            counts=counts,workers=states,configuration_sha256=manifest['configuration_sha256']))
        if status!='running':break
        time.sleep(20)
    # Natural child exits release only their own GPUs. Audit/collection still required.


if __name__=='__main__':main()
