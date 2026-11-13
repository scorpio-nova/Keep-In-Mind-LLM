"""Use released cards on the eight-GPU host for remaining small greedy jobs."""
from pathlib import Path
import fcntl
import json
import os
import signal
import subprocess
import time
import urllib.request

ROOT=Path('/workspace/2026iclr_private_consistency/random_pairwise_selective_cyclic_20261110')
REPO=ROOT.parent/'llm-private-consistency'
OP=ROOT/'operations/v0003_multihost_greedy'
QUEUE=[('qwen3-4b-instruct',2),('ouro-2.6b',2),('phi4-mini-reasoning',1),
       ('nemotron-nano-9b',1),('qwen3-4b-thinking',2),('ouro-2.6b-thinking',2),('qwen3.8-27b',1)]


def read(p):return json.loads(p.read_text())
def atomic(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False
def stop(proc):
    if proc and proc.poll()is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=40)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
def count(model):return len(list((ROOT/'greedy/terminal_index'/model).glob('*.json')))


def main():
    lock=(OP/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(ROOT/'manifest.json')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',
        TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',VLLM_NO_USAGE_STATS='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',
        LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:'+os.environ.get('LD_LIBRARY_PATH',''))
    state=dict(pid=os.getpid(),started_at=time.time(),phase='greedy_only',active=[],history=[],deferred=[])
    running={};port=9790
    def update():
        state['updated_at']=time.time();state['counts']={m:count(m)for m,_ in QUEUE}
        state['active']=[{k:v for k,v in j.items()if k not in ['server','worker']}for j in running.values()]
        atomic(OP/'STATUS.json',state)
    def launch_worker(job):
        model=job['model'];runtime='qwen38'if model=='qwen3.8-27b'else'ouro'
        name=model+'_greedy_8host'
        cmd=[str(REPO/'.runtime'/runtime/'bin/python'),'-u',str(ROOT/'code/experiments/selective_cyclic_20261110/run.py'),
             '--run',str(ROOT),'--model',model,'--worker',name,'--regime','greedy']
        if job.get('port'):cmd+=['--endpoint',f"http://127.0.0.1:{job['port']}"]
        proc=subprocess.Popen(cmd,cwd=ROOT/'code',env=dict(env,CUDA_VISIBLE_DEVICES=''if job.get('port')else','.join(map(str,job['gpus']))),
            stdout=(OP/(name+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        job.update(worker=proc,worker_pid=proc.pid,worker_command=cmd)
    try:
        while time.time()<manifest['deadline']:
            update()
            if all(count(m)==12 or m in state['deferred']for m,_ in QUEUE)and not running:break
            for model,j in list(running.items()):
                if j.get('worker'):
                    if j['worker'].poll()is not None:
                        state['history'].append(dict(model=model,exit_code=j['worker'].returncode,terminal=count(model),at=time.time()))
                        stop(j.get('server'))
                        if count(model)!=12:state['deferred'].append(model)
                        del running[model]
                elif j['server'].poll()is not None:
                    state['history'].append(dict(model=model,reason='server_start_failed',at=time.time()))
                    state['deferred'].append(model);del running[model]
                else:
                    healthy=False
                    try:
                        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{j['port']}/health",timeout=2)as r:healthy=r.status==200
                    except Exception:pass
                    if healthy:launch_worker(j)
                    elif time.time()-j['started_at']>1200:
                        stop(j['server']);state['deferred'].append(model);del running[model]
            # Include active models outside this coordinator by checking physical memory.
            memory={int(l.split(',')[0]):int(l.split(',')[1])for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()}
            reserved={g for j in running.values()for g in j['gpus']}
            for external in read(ROOT/'strong/LAUNCH.json')['jobs']:
                if alive(external['pid']):
                    reserved.update(int(g)for g in external['gpus'].split(','))
            free=[g for g in range(8)if memory[g]<500 and g not in reserved]
            for model,width in QUEUE:
                if model in running or model in state['deferred']or count(model)==12 or len(free)<width:continue
                gpus,free=free[:width],free[width:];spec=manifest['models'][model]
                j=dict(model=model,gpus=gpus,started_at=time.time(),server=None,worker=None)
                running[model]=j
                if spec['backend']=='vllm':
                    port+=1;j['port']=port
                    cmd=[str(REPO/'.runtime/vllm0112/bin/python'),'-m','vllm.entrypoints.openai.api_server','--model',spec['model_path'],
                         '--served-model-name',model,'--trust-remote-code','--host','127.0.0.1','--port',str(port),'--dtype','bfloat16',
                         '--tensor-parallel-size',str(width),'--gpu-memory-utilization','0.90','--max-model-len',str(manifest['context_limits'][model]),
                         '--max-num-seqs','1','--max-num-batched-tokens','8192','--enable-chunked-prefill','--no-enable-prefix-caching',
                         '--generation-config','vllm','--disable-log-requests','--seed','2026']
                    if model.startswith('ouro'):cmd+=['--hf-overrides',json.dumps(dict(total_ut_steps=4,early_exit_threshold=1.0))]
                    proc=subprocess.Popen(cmd,cwd=ROOT/'code',env=dict(env,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus))),stdout=(OP/(model+'_server.log')).open('a'),
                        stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
                    j.update(server=proc,server_pid=proc.pid,server_command=cmd)
                else:launch_worker(j)
                update()
            time.sleep(10)
        state['phase']='complete_with_deferred'if state['deferred']else'complete'
    except Exception as exc:
        state.update(phase='needs_attention',error=repr(exc));raise
    finally:
        for j in running.values():stop(j.get('worker'));stop(j.get('server'))
        update()


if __name__=='__main__':main()
