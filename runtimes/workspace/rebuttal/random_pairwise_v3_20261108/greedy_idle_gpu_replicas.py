"""Use idle cards for identical frozen greedy workers; never create new cases."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

RUN=Path('/workspace/2026iclr_private_consistency/random_pairwise_v3_20261108')
BASE=Path('/workspace/2026iclr_private_consistency/llm-private-consistency')
EVIDENCE=RUN/'operational_amendments/idle_gpu_replicas_20261108_1430'
CODE=RUN/'code'
sys.path.insert(0,str(CODE))
from experiments.random_pairwise_v3_20261108.run import completed,verify


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def atomic(p,value):
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value,indent=2));q.replace(p)
def ready(port):
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://127.0.0.1:{port}/health',timeout=2) as response:return response.status==200
    except Exception:return False
def stop(p):
    if p and p.poll() is None:os.killpg(p.pid,signal.SIGTERM)


def main():
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    lock=(EVIDENCE/'replicas.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=read(RUN/'manifest.json');verify(m)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    candidates=['mimo-7b','qwen3.8-27b','huginn-3.5b']
    slots={};errors=[];port=24500
    def save():
        atomic(EVIDENCE/'status.json',dict(pid=os.getpid(),at=time.time(),phase=read(RUN/'status.json')['phase'],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),errors=errors,
            slots=[dict(model=name,gpu=v['gpu'],port=v.get('port'),server_pid=v['server'].pid if v.get('server') else None,
                workers=[dict(pid=w['process'].pid,alive=w['process'].poll() is None,name=w['name'],index=w['index']) for w in v['workers']],
                terminal=completed(RUN,m,name,'greedy')) for name,v in slots.items()]))
    try:
        while time.time()<m['deadline']:
            state=read(RUN/'status.json');phase=state['phase']
            if phase in ['model_default','complete','original_deadline_or_stop']:break
            for name,v in list(slots.items()):
                if completed(RUN,m,name,'greedy')>=100:
                    for w in v['workers']:stop(w['process'])
                    stop(v.get('server'));del slots[name];continue
                if v.get('server'):
                    if v['server'].poll() is not None:raise RuntimeError(name+' replica server exited; preserve evidence and diagnose')
                    if not ready(v['port']):
                        if time.time()-v['started_at']>1200:raise RuntimeError(name+' replica load exceeded1200s')
                        continue
                for index in range(2 if v.get('port') else 1):
                    previous=next((w for w in v['workers'] if w['index']==index),None)
                    if previous:
                        if previous['process'].poll() is None:continue
                        if previous['process'].returncode:raise RuntimeError(name+' replica worker failed; no unbounded respawn')
                        # A clean completed scan can wait while other workers own the remaining locks.
                        continue
                    runtime='recurrent' if name=='huginn-3.5b' else 'qwen38' if name=='qwen3.8-27b' else 'ouro'
                    worker=f'{name}-greedy-idle-replica-{index}-{time.time_ns()}'
                    cmd=[str(BASE/'.runtime'/runtime/'bin/python'),'-u',str(CODE/'experiments/random_pairwise_v3_20261108/run.py'),
                         '--run',str(RUN),'--model',name,'--worker',worker,'--regime','greedy']
                    if v.get('port'):cmd+=['--endpoint',f"http://127.0.0.1:{v['port']}"]
                    p=subprocess.Popen(cmd,cwd=CODE,env=dict(env,CUDA_VISIBLE_DEVICES='' if v.get('port') else str(v['gpu'])),
                        stdout=(RUN/'logs'/(worker+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
                    v['workers'].append(dict(index=index,name=worker,process=p,command=cmd));save()
            # Main scheduler owns the queue. Replicas only allocate after its greedy queue empties.
            if phase=='greedy' and not state['queue']:
                used={g for slot in state['slots'] for g in slot['gpus']}|{v['gpu'] for v in slots.values()}
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
                memory={int(a):int(b) for a,b in (line.split(',') for line in raw.splitlines())}
                free=[g for g in range(8) if g not in used and memory[g]<500]
                for name in candidates:
                    if not free:break
                    if name in slots or completed(RUN,m,name,'greedy')>=100:continue
                    gpu=free.pop(0);v=dict(gpu=gpu,workers=[],started_at=time.time(),server=None,port=None);spec=m['models'][name]
                    if spec['backend']=='vllm':
                        port+=1;v['port']=port
                        cmd=[str(BASE/'.runtime/vllm0112/bin/python'),'-m','vllm.entrypoints.openai.api_server','--model',spec['model_path'],
                            '--served-model-name',name,'--trust-remote-code','--host','127.0.0.1','--port',str(port),'--dtype','bfloat16',
                            '--tensor-parallel-size','1','--gpu-memory-utilization','0.90','--max-model-len',str(m['context_limits'][name]),
                            '--max-num-seqs','2','--max-num-batched-tokens','8192','--enable-chunked-prefill','--no-enable-prefix-caching',
                            '--generation-config','vllm','--disable-log-requests','--seed','2026']
                        v['server']=subprocess.Popen(cmd,cwd=CODE,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu),VLLM_NO_USAGE_STATS='1',
                            VLLM_WORKER_MULTIPROC_METHOD='spawn',LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:'+os.environ.get('LD_LIBRARY_PATH','')),
                            stdout=(EVIDENCE/(name+'-server.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
                    slots[name]=v;save()
            save();time.sleep(5)
    except BaseException as exc:
        errors.append(dict(at=time.time(),error=str(exc)));save();raise
    finally:
        for v in slots.values():
            for w in v['workers']:stop(w['process'])
            stop(v.get('server'))
        save()

if __name__=='__main__':main()
