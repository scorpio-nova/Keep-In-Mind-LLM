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
    runtime=read(HERE/'overnight_runtime.json');deadline=runtime.get('background_until',runtime['target_report_at'])
    state=dict(status='running',pid=os.getpid(),started_at=time.time(),deadline=deadline,cycles=[],errors=[])
    # Judge runners have their own exclusive locks and are owned by the
    # continuation launcher. This collector never starts a competing runner.
    while time.time()<deadline:
        state['updated_at']=time.time()
        try:
            r=subprocess.run([sys.executable,str(HERE/'overnight.py'),'cycle'],cwd=ROOT,capture_output=True,text=True,timeout=300)
            if r.returncode:raise RuntimeError(r.stderr[-1200:])
            merged=subprocess.run([sys.executable,str(HERE/'merge_judge_recovery.py')],cwd=ROOT,check=True,capture_output=True,text=True,timeout=60)
            if json.loads(merged.stdout)['promoted_this_run']:
                subprocess.run([sys.executable,str(HERE/'overnight.py'),'analyze'],cwd=ROOT,check=True,capture_output=True,text=True,timeout=180)
            subprocess.run([sys.executable,str(HERE/'full_report.py')],cwd=ROOT,check=True,capture_output=True,text=True,timeout=60)
            subprocess.run([sys.executable,str(HERE/'remaining_inventory.py')],cwd=ROOT,check=True,capture_output=True,text=True,timeout=60)
            j=json.loads(r.stdout);state['cycles'].append(dict(at=time.time(),snapshot=j['snapshot'],terminal=j['terminal'],judged=j['judge']['succeeded']))
            state['cycles']=state['cycles'][-40:]
        except Exception as e:
            state['errors'].append(dict(at=time.time(),error=str(e)[:1200]));state['errors']=state['errors'][-20:]
        atomic(HERE/'night_local_status.json',state)
        # Short polling permits timely smoke-to-production handoff. Collection
        # remains every 15 minutes, independent of human/agent message turns.
        until=min(deadline,time.time()+900)
        while time.time()<until:
            time.sleep(min(10,max(0.1,until-time.time())))
    # Final refresh is attempted even if remote SSH fails: local evidence and
    # completed judgments still produce a usable report.
    for action in ['cycle','analyze']:
        r=subprocess.run([sys.executable,str(HERE/'overnight.py'),action],cwd=ROOT,capture_output=True,text=True,timeout=300)
        if r.returncode==0:break
    subprocess.run([sys.executable,str(HERE/'full_report.py')],cwd=ROOT,capture_output=True,text=True,timeout=60)
    state.update(status='collection_deadline_reached',updated_at=time.time())
    atomic(HERE/'night_local_status.json',state)


if __name__=='__main__':main()
