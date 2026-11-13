"""Bounded local collector/judge coordinator; agent heartbeat handles diagnosis."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default


def atomic(p,data):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(data,indent=2)+'\n');q.replace(p)


def alive(pid):
    if not pid:return False
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def main():
    lock=(HERE/'night_local.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runtime=read(HERE/'overnight_runtime.json');deadline=runtime['target_report_at']
    state=dict(status='running',pid=os.getpid(),started_at=time.time(),deadline=deadline,cycles=[],errors=[])
    production=None
    while time.time()<deadline:
        state['updated_at']=time.time()
        try:
            r=subprocess.run([sys.executable,str(HERE/'overnight.py'),'cycle'],cwd=ROOT,capture_output=True,text=True,timeout=300)
            if r.returncode:raise RuntimeError(r.stderr[-1200:])
            subprocess.run([sys.executable,str(HERE/'full_report.py')],cwd=ROOT,check=True,capture_output=True,text=True,timeout=60)
            j=json.loads(r.stdout);state['cycles'].append(dict(at=time.time(),snapshot=j['snapshot'],terminal=j['terminal'],judged=j['judge']['succeeded']))
            state['cycles']=state['cycles'][-40:]
            judge=read(HERE/'v2_judge_v26pro/status.json',{})
            smoke_pid=runtime.get('judge_smoke_v26pro_pid')
            if production is None and not alive(smoke_pid) and judge.get('succeeded',0)>0 and not judge.get('errors'):
                production=subprocess.Popen([sys.executable,'-u',str(HERE/'overnight.py'),'judge','--deadline',str(deadline),'--concurrency','6'],cwd=ROOT,stdout=(HERE/'judge_production.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
                runtime['judge_production_pid']=production.pid;atomic(HERE/'overnight_runtime.json',runtime)
                state['judge_production_pid']=production.pid
            if production is not None and production.poll() is not None:
                state['judge_exit_code']=production.returncode
        except Exception as e:
            state['errors'].append(dict(at=time.time(),error=str(e)[:1200]));state['errors']=state['errors'][-20:]
        atomic(HERE/'night_local_status.json',state)
        # Short polling permits timely smoke-to-production handoff. Collection
        # remains every 15 minutes, independent of human/agent message turns.
        until=min(deadline,time.time()+900)
        while time.time()<until:
            if production is None and not alive(runtime.get('judge_smoke_v26pro_pid')):
                j=read(HERE/'v2_judge_v26pro/status.json',{})
                if j.get('succeeded',0)>0 and not j.get('errors'):
                    production=subprocess.Popen([sys.executable,'-u',str(HERE/'overnight.py'),'judge','--deadline',str(deadline),'--concurrency','6'],cwd=ROOT,stdout=(HERE/'judge_production.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
                    runtime['judge_production_pid']=production.pid;atomic(HERE/'overnight_runtime.json',runtime)
                    state['judge_production_pid']=production.pid;atomic(HERE/'night_local_status.json',state)
            time.sleep(min(10,max(0.1,until-time.time())))
    # Final refresh is attempted even if remote SSH fails: local evidence and
    # completed judgments still produce a usable report.
    for action in ['cycle','analyze']:
        r=subprocess.run([sys.executable,str(HERE/'overnight.py'),action],cwd=ROOT,capture_output=True,text=True,timeout=300)
        if r.returncode==0:break
    subprocess.run([sys.executable,str(HERE/'full_report.py')],cwd=ROOT,capture_output=True,text=True,timeout=60)
    state.update(status='nine_hour_report_ready',updated_at=time.time())
    atomic(HERE/'night_local_status.json',state)


if __name__=='__main__':main()
