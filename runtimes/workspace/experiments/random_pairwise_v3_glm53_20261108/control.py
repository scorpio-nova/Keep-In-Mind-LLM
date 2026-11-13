"""Two API workers, shared-S0 locking, audited global twelve-model phase gate."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.run_inventory_grid import atomic_json
from experiments.random_pairwise_v3_glm53_20261108.run import completed,verify
RUN=ROOT/'rebuttal/random_pairwise_v3_glm53_20261108'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30043','root@127.0.0.1']
REMOTE='/workspace/2026iclr_private_consistency/random_pairwise_v3_20261108'


def remote_gate(ready):
    script="""
from pathlib import Path
import json,time
r=Path('REMOTE');s=json.loads((r/'status.json').read_text())
if PUBLISH_MARKER:
 p=r/'GLM53_GREEDY_READY.json';q=p.with_suffix('.tmp')
 q.write_text(json.dumps(dict(at=time.time(),model='glm-5.3',terminal=100,required=100,local_configuration_sha256='CONFIG')));q.replace(p)
print(json.dumps(dict(at=time.time(),phase=s['phase'],counts=s['completed'],gpu_greedy_barrier=(r/'GREEDY_BARRIER.json').exists(),glm_marker=(r/'GLM53_GREEDY_READY.json').exists())))
""".replace('REMOTE',REMOTE).replace('PUBLISH_MARKER','True' if ready else 'False').replace('CONFIG',json.loads((RUN/'manifest.json').read_text())['configuration_sha256'])
    p=subprocess.run(SSH+['python3 -'],input=script,text=True,capture_output=True,timeout=45)
    if p.returncode:raise RuntimeError('GPU phase gate SSH unavailable: '+p.stderr[-250:])
    data=json.loads(p.stdout);atomic_json(RUN/'GPU_GATE_STATUS.json',data);return data


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=json.loads((RUN/'manifest.json').read_text());verify(m)
    (RUN/'logs').mkdir(exist_ok=True)
    state=dict(pid=os.getpid(),phase='greedy',started_at=time.time(),concurrency=2,deadline=m['deadline'],errors=[])
    children={};regime='greedy';gate={};last_gate=0;last_analysis=0
    def save():
        state.update(updated_at=time.time(),phase=regime,completed={a:completed(RUN,m,'glm-5.3',a) for a in m['sampling_regimes']},
                     workers={str(i):dict(pid=p.pid,alive=p.poll() is None) for i,p in children.items()})
        atomic_json(RUN/'status.json',state)
    try:
        while time.time()<m['deadline']:
            count=completed(RUN,m,'glm-5.3','greedy')
            if time.time()-last_gate>=30:
                try:gate=remote_gate(count==100);state.pop('gate_error',None)
                except Exception as exc:state['gate_error']=str(exc);gate={}
                last_gate=time.time()
            if count==100 and regime=='greedy':
                if any(p.poll() is None for p in children.values()):save();time.sleep(2);continue
                state['greedy_complete_at']=state.get('greedy_complete_at',time.time())
                if not gate.get('gpu_greedy_barrier') or not gate.get('glm_marker'):
                    state['waiting_for_all_model_greedy']=True;save();time.sleep(5);continue
                atomic_json(RUN/'GREEDY_BARRIER.json',dict(at=time.time(),api_greedy=100,gpu_gate=gate))
                regime='model_default';children={};state['waiting_for_all_model_greedy']=False
            if completed(RUN,m,'glm-5.3',regime)==100:
                state['finished_at']=time.time();state['outcome']='complete';break
            for i in range(2):
                old=children.get(i)
                if old and old.poll() is None:continue
                if old and old.returncode:
                    raise RuntimeError(f'API worker {i} exited {old.returncode}; bounded request retries already exhausted; inspect logs and evidence')
                name=f'glm53-{regime}-{i}-{time.time_ns()}'
                cmd=[sys.executable,'-u',str(Path(__file__).with_name('run.py')),'--run',str(RUN),'--model','glm-5.3','--worker',name,'--regime',regime]
                children[i]=subprocess.Popen(cmd,cwd=ROOT,stdout=(RUN/'logs'/(name+'.log')).open('a'),stderr=subprocess.STDOUT,start_new_session=True)
            if time.time()-last_analysis>=60:
                p=subprocess.run([sys.executable,str(RUN/'pipeline.py'),'cycle'],cwd=ROOT,capture_output=True,text=True,timeout=90)
                state['analysis']=dict(returncode=p.returncode,output=(p.stdout+p.stderr)[-900:]);last_analysis=time.time()
            save();time.sleep(5)
        else:state['outcome']='original_deadline_reached'
    except BaseException as exc:
        state['outcome']='needs_diagnosis';state['errors'].append(dict(at=time.time(),error=str(exc)));raise
    finally:
        for p in children.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        save()

if __name__=='__main__':main()
