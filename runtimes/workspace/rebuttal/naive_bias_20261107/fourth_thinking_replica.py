"""Bounded extra replica on completed Ouro1.4 GPU0 plus idle GPU7."""
from pathlib import Path
import json
import os
import signal
import subprocess
import time
import urllib.request

RUN=Path('/workspace/2026iclr_private_consistency/anti_shortcut_v2_20261107')
BASE=Path('/workspace/2026iclr_private_consistency/llm-private-consistency')


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def stop(pid):
    if alive(pid):os.killpg(pid,signal.SIGTERM)


def main():
    assert not (RUN/'fourth_replica_status.json').exists()
    original=json.loads((RUN/'pilot_status.json').read_text())
    for arm in ['greedy','model_default']:
        assert len(list((RUN/arm/'units/ouro-2.6b').glob('*.json')))==32
    retired=next(s for s in original['slots'] if s['model']=='ouro-2.6b')
    cmdline=Path(f"/proc/{retired['pid']}/cmdline").read_bytes().decode()
    assert 'vllm.entrypoints.openai.api_server' in cmdline
    stop(retired['pid'])
    slot=next(s for s in original['slots'] if s['model']=='qwen3-4b-thinking')
    command=list(slot['command']);command[command.index('--port')+1]='9434'
    state=dict(phase='waiting_for_gpu_release',pid=os.getpid(),started_at=time.time(),deadline=original['deadline'],gpus=[1,6],port=9434,workers=[],retired_server_pid=retired['pid'],command=command)
    def write():
        state['updated_at']=time.time();p=RUN/'fourth_replica_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(state,indent=2));q.replace(p)
    write()
    try:
        until=time.time()+90
        while True:
            text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
            memory={int(a):int(b) for a,b in (line.split(',') for line in text.splitlines())}
            if all(memory[g]<500 for g in [1,6]):break
            if time.time()>until:raise RuntimeError('GPUs not free; refusing overlap')
            time.sleep(2)
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',VLLM_NO_USAGE_STATS='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:'+os.environ.get('LD_LIBRARY_PATH',''))
        server=subprocess.Popen(command,cwd=RUN/'code',env=dict(env,CUDA_VISIBLE_DEVICES='1,6'),stdout=(RUN/'logs/server-thinking-fourth.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        state.update(server_pid=server.pid,phase='loading');write()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));until=time.time()+1200
        while True:
            try:
                with opener.open('http://127.0.0.1:9434/health',timeout=3) as r:
                    if r.status==200:break
            except Exception:pass
            if not alive(server.pid) or time.time()>until:raise RuntimeError('Extra replica loading failed')
            time.sleep(10)
        for arm in ['greedy','model_default']:
            name='qwen3-4b-thinking-'+arm+'-fourth'
            cmd=[str(BASE/'.runtime/ouro/bin/python'),'-u',str(RUN/'code/experiments/anti_shortcut_v2_20261107/run.py'),'--run',str(RUN),'--model','qwen3-4b-thinking','--worker',name,'--endpoint','http://127.0.0.1:9434','--regime',arm,'--pilot-only','--limit-units','32']
            worker=subprocess.Popen(cmd,cwd=RUN/'code',env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=(RUN/'logs'/(name+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
            state['workers'].append(dict(worker=name,regime=arm,pid=worker.pid,command=cmd));write()
        state['phase']='running';write()
        while time.time()<state['deadline']:
            current=json.loads((RUN/'pilot_status.json').read_text())
            counts={arm:len(list((RUN/arm/'units/qwen3-4b-thinking').glob('*.json'))) for arm in ['greedy','model_default']}
            state['terminal_units']=counts;write()
            if all(n>=32 for n in counts.values()) or current.get('services_stopped') or not alive(current['pid']):break
            if not alive(state['server_pid']):raise RuntimeError('Extra replica server stopped')
            time.sleep(20)
        state['phase']='finished'
    except Exception as e:state.update(phase='needs_diagnosis',error=str(e))
    finally:
        for w in state['workers']:stop(w['pid'])
        if state.get('server_pid'):stop(state['server_pid'])
        state['services_stopped']=True;write()


if __name__=='__main__':main()
