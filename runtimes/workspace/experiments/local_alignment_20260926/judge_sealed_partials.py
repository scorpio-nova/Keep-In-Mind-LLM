"""Sequential frozen judging of complete outputs from sealed partial cohorts."""
from pathlib import Path
import fcntl,json,os,subprocess,sys,time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEADLINE=1790386850
MODELS=['phi4-mini-reasoning','mimo-7b','ouro-2.6b-thinking','ouro-1.4b-thinking','huginn-3.5b']

def save(s):
    p=HERE/'partial_judge_status.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(s,indent=2));tmp.replace(p)

def main():
    lock=(HERE/'partial_judge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(status='running',pid=os.getpid(),deadline=DEADLINE,completed=[],errors=[],scope='No partial-cohort publication')
    for model in MODELS:
        if (HERE/'evaluation_partial'/model/'completion_audit.json').exists():
            state['completed'].append(model);continue
        if time.time()>=DEADLINE:break
        state.update(model=model,updated_at=time.time());save(state)
        with (HERE/'logs'/('judge-partial-'+model+'.log')).open('a') as log:
            p=subprocess.Popen([sys.executable,'-u',str(HERE/'evaluate_partial.py'),'--model',model],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state['judge_pid']=p.pid;save(state)
            try:p.wait(timeout=max(1,DEADLINE-time.time()))
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                state.update(status='time_budget_reached',updated_at=time.time());save(state);return
        if p.returncode==0:state['completed'].append(model)
        else:state['errors'].append(dict(model=model,exit=p.returncode))
    state.update(status='complete' if len(state['completed'])==len(MODELS) else 'time_budget_reached',model=None,judge_pid=None,updated_at=time.time());save(state)

if __name__=='__main__':main()
