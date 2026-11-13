"""Run Nanbeige/Llama concurrently, then Qwen; global greedy-first barrier."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import itertools
import json
import os
import subprocess
import time

HERE=Path(__file__).resolve().parent
PYTHON='/workspace/2026iclr_private_consistency/llm-private-consistency/.runtime/qwen38/bin/python'


def atomic(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def count(root,regime,key):return len(list((root/regime/'results'/key).glob('*.json')))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);args=ap.parse_args();root=Path(args.root)
    lock=(root/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((HERE/'manifest.json').read_text());jobs={};rounds=[]
    atomic(root/'runtime.json',dict(pid=os.getpid(),state='running',root=str(root),started_at=time.time(),configuration_sha256=manifest['configuration_sha256']))
    def update(state,phase,error=None):
        counts={regime:{key:count(root,regime,key) for key in manifest['models']} for regime in manifest['sampling_regimes']}
        atomic(root/'status.json',dict(pid=os.getpid(),state=state,phase=phase,updated_at=time.time(),counts=counts,
            planned=600,jobs=jobs,error=error,configuration_sha256=manifest['configuration_sha256']))
    def launch(key,regime,gpus,label):
        used=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
        memory={x.split(',')[0].strip():int(x.split(',')[1]) for x in used.splitlines()}
        assert all(memory[g]<500 for g in gpus.split(',')), 'GPU occupied before launch '+gpus
        name=key+'_'+regime+'_'+label
        cmd=[PYTHON,'-u',str(HERE/'worker.py'),'--root',str(root),'--model',key,'--regime',regime,'--worker',name]
        env={**os.environ,'CUDA_VISIBLE_DEVICES':gpus,'HF_HUB_OFFLINE':'1','HF_HOME':'/workspace/hf_cache',
            'TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'}
        log=(root/'logs'/(name+'.log')).open('a')
        proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs[name]=dict(model=key,regime=regime,gpus=gpus,pid=proc.pid,state='running',command=cmd)
        return name,proc
    for regime in manifest['sampling_regimes']:
        if regime=='model_default':assert all(count(root,'greedy',k)==100 for k in manifest['models'])
        phase=regime+'_nanbeige_llama'
        active=[]
        for key,gpus,label in [('nanbeige33','0,1','primary'),('llama70','2,3,4,5','primary'),('nanbeige33','6,7','replica')]:
            if count(root,regime,key)<100:active.append(launch(key,regime,gpus,label))
        while active:
            for name,proc in list(active):
                code=proc.poll()
                if code is not None:
                    jobs[name].update(state='exited',exit_code=code);active.remove((name,proc))
                    if code:jobs[name]['requires_attention']=True
            update('running',phase)
            if active:time.sleep(20)
        if any(count(root,regime,k)!=100 for k in ['nanbeige33','llama70']):
            update('needs_attention',phase,'Workers exited before 100 terminal branches; raw evidence retained; no automatic retries');return
        phase=regime+'_qwen'
        if count(root,regime,'qwen122')<100:
            # The OS may need a short interval to release the previous workers' CUDA contexts.
            name,proc=launch('qwen122',regime,'0,1,2,3,4,5,6,7','primary')
            while proc.poll() is None:update('running',phase);time.sleep(20)
            jobs[name].update(state='exited',exit_code=proc.returncode)
        if count(root,regime,'qwen122')!=100:
            update('needs_attention',phase,'Qwen exited before 100 terminal branches; preserve logs and prefixes');return
        atomic(root/(regime.upper()+'_COMPLETE.json'),dict(at=time.time(),counts={k:count(root,regime,k) for k in manifest['models']}))
    update('generation_complete','complete')
    atomic(root/'GENERATION_COMPLETE.json',dict(at=time.time(),planned=600,terminal=600,judge='not_run',
        note='Terminal coverage includes honest generation/model failures; graph and privacy success are separate'))


if __name__=='__main__':main()
