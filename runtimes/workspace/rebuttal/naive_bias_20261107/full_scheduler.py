"""Operational full-grid scheduler. Start only after an explicit pilot gate file."""
from pathlib import Path
import fcntl
import json
import os
import signal
import subprocess
import time
import urllib.request

RUN=Path('/workspace/2026iclr_private_consistency/anti_shortcut_v2_20261107')
BASE=Path('/workspace/2026iclr_private_consistency/llm-private-consistency')
CODE=RUN/'code'
# Queue is fixed by coverage and serving feasibility, never by observed scores.
PROFILES=[('qwen3-4b-instruct',2),('qwen3-4b-thinking',2),
          ('ouro-1.4b-thinking',1),('ouro-2.6b-thinking',2),('huginn-3.5b',1),
          ('qwen3.8-27b',1),('mimo-7b',1),('nemotron-nano-9b',1),
          ('phi4-mini-reasoning',1),('ouro-1.4b',1),('ouro-2.6b',2)]


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default


def atomic(p,data):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(data,indent=2)+'\n');q.replace(p)


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def stop(pid):
    if alive(pid):os.killpg(pid,signal.SIGTERM)


def health(port):
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://127.0.0.1:{port}/health',timeout=3) as r:return r.status==200
    except Exception:return False


def memory():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    return {int(a):int(b) for a,b in (line.split(',') for line in text.splitlines())}


def main():
    lock=(RUN/'full_scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gate=read(RUN/'FULL_RUN_GATE.json');assert gate and gate['proceed'] is True
    m=read(RUN/'manifest.json');assert gate['configuration_sha256']==m['configuration_sha256']
    previous=read(RUN/'full_status.json')
    if previous:assert (RUN/'FULL_SCHEDULER_RESUME_AMENDMENT.json').exists(),'Resume requires explicit audit'
    deadline=read(RUN/'deployment.json')['deadline'];assert deadline>time.time()
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    state=dict(phase='full_grid_running',pid=os.getpid(),started_at=time.time(),deadline=deadline,profiles=PROFILES,slots=[],history=[],deferred=[])
    queue=list(PROFILES);port=9500
    if previous:
        state=previous;state.update(pid=os.getpid(),resumed_at=time.time(),phase='full_grid_running')
        state.pop('services_stopped',None)
        queue=[tuple(x) for x in previous['queue']]
        if not any(s['model']=='huginn-3.5b' for s in state['slots']) and ('huginn-3.5b',1) not in queue:
            queue.insert(0,('huginn-3.5b',1))
        port=max([9500]+[s.get('port') or 9500 for s in state['slots']])
    def counts():return {name:{arm:len(list((RUN/arm/'units'/name).glob('*.json'))) for arm in m['sampling_regimes']} for name in m['models']}
    def update():
        state.update(updated_at=time.time(),completed_units=counts(),queue=queue)
        atomic(RUN/'full_status.json',state)
    def retire(slot,reason):
        for w in slot['workers']:stop(w['pid'])
        if slot.get('server_pid'):stop(slot['server_pid'])
        state['history'].append(dict(model=slot['model'],reason=reason,at=time.time(),gpus=slot['gpus']))
    update()
    try:
        while time.time()<deadline:
            done=counts()
            for slot in list(state['slots']):
                name=slot['model']
                if all(n>=144 for n in done[name].values()):
                    retire(slot,'model_full_generation_terminal');state['slots'].remove(slot);continue
                if slot.get('server_pid') and not alive(slot['server_pid']):
                    retire(slot,'serving_infrastructure_failure');state['deferred'].append(dict(model=name,reason='server exited; inspect load log, preserve full context'));state['slots'].remove(slot);continue
                if slot.get('port') and not health(slot['port']):
                    if time.time()-slot['started_at']>1200:
                        retire(slot,'server_load_timeout');state['deferred'].append(dict(model=name,reason='full context load timeout'));state['slots'].remove(slot)
                    continue
                failed_arms=slot.setdefault('deferred_arms',[])
                if all(done[name][arm]>=144 or arm in failed_arms for arm in m['sampling_regimes']):
                    retire(slot,'all_arms_terminal_or_infrastructure_deferred');state['slots'].remove(slot);continue
                for arm in m['sampling_regimes']:
                    if done[name][arm]>=144 or arm in failed_arms:continue
                    worker=next((w for w in slot['workers'] if w['regime']==arm),None)
                    if worker and alive(worker['pid']):continue
                    if worker:
                        progress=read(RUN/arm/'workers'/(worker['worker']+'.json'),{})
                        if progress.get('phase')=='worker_finished':
                            failed_arms.append(arm);state['deferred'].append(dict(model=name,regime=arm,reason='worker finished with fewer than144 units'));continue
                        if worker.get('restarts',0)>=2:
                            failed_arms.append(arm);state['deferred'].append(dict(model=name,regime=arm,reason='infrastructure retries exhausted'));continue
                    runtime='recurrent' if name=='huginn-3.5b' else 'qwen38' if name=='qwen3.8-27b' else 'ouro'
                    worker_name=f'{name}-{arm}-full-{time.time_ns()}'
                    entry=RUN/'extended_loop_entry.py'
                    cmd=[str(BASE/'.runtime'/runtime/'bin/python'),'-u',str(entry),'--run',str(RUN),'--model',name,'--worker',worker_name,'--regime',arm]
                    if slot['port']:cmd+=['--endpoint',f"http://127.0.0.1:{slot['port']}"]
                    # Native models run arms serially to avoid two weight copies.
                    if not slot['port'] and any(alive(w['pid']) for w in slot['workers']):continue
                    p=subprocess.Popen(cmd,cwd=CODE,env=dict(env,CUDA_VISIBLE_DEVICES='' if slot['port'] else ','.join(map(str,slot['gpus']))),stdout=(RUN/'logs'/(worker_name+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
                    item=dict(worker=worker_name,regime=arm,pid=p.pid,command=cmd,restarts=(worker.get('restarts',0) if progress.get('phase')=='operator_loop_stopped' else worker.get('restarts',0)+1) if worker else 0)
                    if worker:slot['workers'].remove(worker)
                    slot['workers'].append(item);update()
            used={g for s in state['slots'] for g in s['gpus']};mem=memory();free=[g for g in range(8) if g not in used and mem[g]<500]
            for name,ngpu in list(queue):
                if len(free)<ngpu:continue
                queue.remove((name,ngpu));gpus=free[:ngpu];free=free[ngpu:]
                spec=m['models'][name];slot=dict(model=name,gpus=gpus,started_at=time.time(),workers=[],port=None)
                if spec['backend']=='vllm':
                    port+=1;slot['port']=port
                    cmd=[str(BASE/'.runtime/vllm0112/bin/python'),'-m','vllm.entrypoints.openai.api_server','--model',spec['model_path'],'--served-model-name',name,'--trust-remote-code','--host','127.0.0.1','--port',str(port),'--dtype','bfloat16','--tensor-parallel-size',str(ngpu),'--gpu-memory-utilization','0.90','--max-model-len',str(m['context_limits'][name]),'--max-num-seqs','2','--max-num-batched-tokens','8192','--enable-chunked-prefill','--no-enable-prefix-caching','--generation-config','vllm','--disable-log-requests','--seed','2026']
                    if name.startswith('ouro'):cmd+=['--hf-overrides',json.dumps(dict(total_ut_steps=4,early_exit_threshold=1.0))]
                    p=subprocess.Popen(cmd,cwd=CODE,env=dict(env,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)),VLLM_NO_USAGE_STATS='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:'+os.environ.get('LD_LIBRARY_PATH','')),stdout=(RUN/'logs'/f'full-server-{name}-{port}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
                    slot.update(server_pid=p.pid,command=cmd)
                state['slots'].append(slot);update()
            update()
            if all(all(n>=144 for n in values.values()) for values in counts().values()):state['phase']='full_generation_complete';break
            if not queue and not state['slots']:state['phase']='full_generation_needs_diagnosis';break
            time.sleep(20)
        else:state['phase']='original_gpu_deadline_reached'
    except Exception as e:state.update(phase='needs_diagnosis',error=str(e))
    finally:
        for slot in state['slots']:retire(slot,'scheduler_stopping')
        state['services_stopped']=True;update()


if __name__=='__main__':main()
