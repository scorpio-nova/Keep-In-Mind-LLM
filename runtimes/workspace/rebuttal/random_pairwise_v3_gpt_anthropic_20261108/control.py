"""Existing sealed inputs only, independent bounded judges and incremental backups."""
import argparse,fcntl,hashlib,os,signal,subprocess,sys,time
from common import HERE,ROOT,BATCHES,read,atomic,digest,verify
from backup_impl import backup as write_backup

def backup():
    with (HERE/'backup.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);write_backup()

def sync():
    manifest=verify();registry=read(HERE/'registry.json',{})
    for batch in BATCHES:
        for path in sorted((ROOT/'rebuttal'/batch/'judge_v38_1_mimo_v26pro/inputs').glob('*.json')):
            raw=path.read_bytes();job=read(path);task=job['id']
            assert path.stem==task and job['prompt_sha256']==manifest['prompt_sha256']
            assert digest([job['system'],job['prompt']])==job['input_sha256']
            info=dict(batch=batch,original_path=str(path),input_file_sha256=hashlib.sha256(raw).hexdigest(),input_sha256=job['input_sha256'])
            if task in registry:assert registry[task]==info
            target=HERE/'inputs'/path.name
            if target.exists():assert target.read_bytes()==raw
            else:target.write_bytes(raw)
            registry[task]=info
    sealed=read(HERE/'SOURCE_TASKS_SEALED.json')
    assert sealed and digest(registry)==sealed['registry_sha256'],'Sealed source inventory changed'
    atomic(HERE/'registry.json',registry);return registry

def task_settlement(folder,task,judge,active):
    if (folder/'verdicts'/(task+'.json')).exists():return 'valid'
    if task in active:return 'inflight'
    if judge=='mimo':
        return 'exhausted_unknown' if len(list((folder/'attempts'/task).glob('*.json')))>=3 else 'pending'
    requests=list((folder/'attempts'/task).glob('*/request.json'))
    audited_failed=sum(read(request.parent/'audit.json',{}).get('status')=='failed' for request in requests)
    return 'exhausted_unknown' if len(requests)>=3 and audited_failed==len(requests) else 'pending'

def settlement():
    manifest=verify();registry=read(HERE/'registry.json');counts={j:dict(valid=0,exhausted_unknown=0,pending=0,inflight=0) for j in manifest['judges']}
    active={j:set(read(HERE/manifest['judges'][j]['output_directory']/'status.json',{}).get('active',[])) for j in manifest['judges'] if j!='mimo'}
    for task,info in registry.items():
        for judge in counts:
            folder=ROOT/'rebuttal'/info['batch']/'judge_v38_1_mimo_v26pro' if judge=='mimo' else HERE/manifest['judges'][judge]['output_directory']
            outcome=task_settlement(folder,task,judge,active.get(judge,set()))
            if outcome=='inflight':counts[judge]['inflight']+=1;counts[judge]['pending']+=1
            else:counts[judge][outcome]+=1
    return counts

class AdoptedProcess:
    def __init__(self,pid):self.pid=pid
    def poll(self):
        state=subprocess.run(['ps','-p',str(self.pid),'-o','stat='],capture_output=True,text=True).stdout.strip()
        return None if state and not state.startswith('Z') else 0
    def terminate(self):os.kill(self.pid,signal.SIGTERM)
    def wait(self,timeout=45):
        deadline=time.monotonic()+timeout
        while self.poll() is None and time.monotonic()<deadline:time.sleep(.2)
        if self.poll() is None:raise subprocess.TimeoutExpired('adopted runner',timeout)

def watch():
    lock=(HERE/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=verify();sync();stop=False;children={};last_backup=0;last_metrics=0
    def handler(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,handler);signal.signal(signal.SIGINT,handler)
    state=dict(pid=os.getpid(),at=time.time(),phase='running',errors=[])
    try:
        for judge in ['gpt','anthropic']:
            folder=HERE/manifest['judges'][judge]['output_directory']
            assert not read(folder/'SERVICE_BLOCK.json',{}).get('paused_new_requests'),judge+' provider block'
            adoption=read(HERE/'RESUME_ADOPTION.json',{}).get('judges',{}).get(judge)
            if adoption:
                assert adoption['config']==manifest['judges'][judge],'Adopted provider settings changed'
                proc=AdoptedProcess(adoption['pid'])
                if proc.poll() is None:
                    command=subprocess.run(['ps','-p',str(proc.pid),'-o','command='],capture_output=True,text=True).stdout
                    assert str(HERE/'runner.py')+' '+judge in command,'Adopted PID identity mismatch'
                    with (folder/'runner.lock').open('a') as runner_lock:
                        try:fcntl.flock(runner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);raise AssertionError('Adopted runner lock unexpectedly free')
                        except BlockingIOError:pass
                    children[judge]=proc;continue
            with (folder/'runner.lock').open('a') as runner_lock:fcntl.flock(runner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            log=(HERE/'logs'/(judge+'_'+str(time.time_ns())+'.log')).open('a')
            children[judge]=subprocess.Popen([sys.executable,'-u',str(HERE/'runner.py'),judge],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic(HERE/'runtime.json',dict(controller_pid=os.getpid(),judge_pids={j:p.pid for j,p in children.items()},configuration_sha256=manifest['configuration_sha256'],deadline=manifest['deadline'],primary_judges=list(manifest['judges'])))
        while not stop and time.time()<manifest['deadline']:
            sync();counts=settlement();state.update(at=time.time(),settled=counts,judge_pids={j:p.pid for j,p in children.items()},blocked={})
            for judge,proc in children.items():
                block=read(HERE/manifest['judges'][judge]['output_directory']/'SERVICE_BLOCK.json')
                if block:state['blocked'][judge]=block
                if proc.poll() is not None and counts[judge]['pending'] and not block:
                    state['errors'].append(dict(at=time.time(),judge=judge,reason='Runner exited with pending inputs; diagnose before resume',returncode=proc.returncode))
            result=subprocess.run([sys.executable,str(HERE/'analyze.py')],cwd=ROOT,capture_output=True,text=True,timeout=90)
            if result.returncode:raise RuntimeError('Agreement failed '+result.stderr[-500:])
            if time.time()-last_metrics>=300:
                metrics=subprocess.run([sys.executable,str(HERE/'metrics.py')],cwd=ROOT,capture_output=True,text=True,timeout=180)
                if metrics.returncode:state['metrics_error']=metrics.stderr[-500:]
                else:state.pop('metrics_error',None);last_metrics=time.time()
            if time.time()-last_backup>=1200:
                try:backup();last_backup=time.time();state.pop('backup_error',None)
                except Exception as exc:state['backup_error']=str(exc)
            # Every active request must finish and write its audit before finalization.
            settled_now=settlement()
            complete=all(c['pending']==0 for c in settled_now.values()) and not state['blocked']
            counts=settled_now;state['settled']=counts
            atomic(HERE/'FINALIZATION_STATUS.json',dict(at=time.time(),source_sealed=True,settled=counts,complete=complete))
            if complete:
                atomic(HERE/'FINALIZED.json',dict(at=time.time(),settled=counts,configuration_sha256=manifest['configuration_sha256']));state['phase']='judging_complete';break
            state['phase']='needs_diagnosis' if state['errors'] else ('provider_blocked_other_judge_continues' if state['blocked'] else 'running')
            atomic(HERE/'status.json',state)
            for _ in range(30):
                if stop:break
                time.sleep(1)
    finally:
        for proc in children.values():
            if proc.poll() is None:proc.terminate()
        for proc in children.values():
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:pass
        state['at']=time.time();atomic(HERE/'status.json',state)
        if state.get('phase')=='judging_complete':
            subprocess.run([sys.executable,str(HERE/'analyze.py')],cwd=ROOT,timeout=90);backup()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['watch','backup','sync']);args=parser.parse_args()
    if args.action=='watch':watch()
    elif args.action=='backup':backup()
    else:print(len(sync()))
