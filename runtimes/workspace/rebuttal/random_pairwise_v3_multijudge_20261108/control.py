"""Continuously add new original judge inputs, score, compare, and back up."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from common import HERE,ROOT,BATCHES,read,atomic,digest,verify

SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30043','root@127.0.0.1']


def sync():
    manifest=verify();registry=read(HERE/'registry.json',{})
    for batch in BATCHES:
        original=ROOT/'rebuttal'/batch/'judge_v38_1_mimo_v26pro'
        for p in sorted((original/'inputs').glob('*.json')):
            raw=p.read_bytes();job=json.loads(raw);task=job['id']
            assert p.stem==task and job['prompt_sha256']==manifest['prompt_sha256'] and job['protocol_version']==manifest['prompt_version']
            assert digest([job['system'],job['prompt']])==job['input_sha256']
            info=dict(batch=batch,original_path=str(p),input_file_sha256=hashlib.sha256(raw).hexdigest(),input_sha256=job['input_sha256'])
            if task in registry:assert registry[task]==info,'Original input changed'
            registry[task]=info;target=HERE/'inputs'/p.name
            if target.exists():assert target.read_bytes()==raw,'Copied input changed'
            else:
                temporary=target.with_suffix('.tmp');temporary.write_bytes(raw);temporary.replace(target)
    atomic(HERE/'registry.json',registry)
    return len(registry)


def maybe_finish(manifest):
    if any(read(HERE/(j.upper()+'_QUOTA_BLOCK.json'),{}).get('paused_new_requests') for j in ['glm','deepseek']):
        return False
    original=[read(ROOT/'rebuttal'/batch/'INITIAL_RESULTS.json',{}) for batch in BATCHES]
    if not all(d.get('terminal')==d.get('planned') and d.get('planned',0)>0 for d in original):return False
    registry=read(HERE/'registry.json',{})
    sealed=dict(source_batches={batch:dict(planned=d['planned'],terminal=d['terminal'],snapshot=d['snapshot']) for batch,d in zip(BATCHES,original)},
                task_count=len(registry),registry_sha256=digest(registry))
    existing=read(HERE/'SOURCE_TASKS_SEALED.json')
    if existing:assert existing['registry_sha256']==sealed['registry_sha256'],'Sealed task inventory changed'
    else:atomic(HERE/'SOURCE_TASKS_SEALED.json',dict(at=time.time(),**sealed))
    settled={j:dict(verdict=0,exhausted=0,pending=0) for j in ['mimo','glm','deepseek']}
    excluded=set(manifest.get('transport_amendment',{}).get('excluded_unsent_request_files',[]))
    for task,info in registry.items():
        for j in settled:
            root=ROOT/'rebuttal'/info['batch']/'judge_v38_1_mimo_v26pro' if j=='mimo' else HERE/manifest['judges'][j].get('output_directory',j)
            if (root/'verdicts'/(task+'.json')).exists():settled[j]['verdict']+=1;continue
            attempts=list((root/'attempts'/task).glob('*.json')) if j=='mimo' else [p for p in (root/'attempts'/task).glob('*/request.json') if str(p.relative_to(HERE)) not in excluded]
            settled[j]['exhausted' if len(attempts)>=3 else 'pending']+=1
    atomic(HERE/'FINALIZATION_STATUS.json',dict(at=time.time(),settled=settled,source_sealed=True))
    return all(v['pending']==0 for v in settled.values())


def backup():
    # Incremental archives preserve every immutable raw file without repeatedly
    # multiplying the large transcript corpus on the local disk.
    previous=read(HERE/'BACKUP_INDEX.json',{});hashes={};changed={}
    paths=[]
    for folder in ['inputs','glm','deepseek','deepseek_wakemeup','preflight_versions']:
        paths+=list((HERE/folder).rglob('*'))
    paths+=list(HERE.glob('*.py'))+list(HERE.glob('*.json'))+list(HERE.glob('*.md'))+list(HERE.glob('*.csv'))
    for p in paths:
        if not p.is_file() or p.suffix in ['.lock','.tmp'] or p.name in ['BACKUP_INDEX.json','BACKUP_STATUS.json']:continue
        rel=str(p.relative_to(HERE));h=hashlib.sha256(p.read_bytes()).hexdigest();hashes[rel]=h
        if previous.get(rel)!=h:changed[rel]=h
    if not changed:return
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    archive=HERE/'backups'/(stamp+'.tar.gz')
    with tarfile.open(archive,'w:gz') as tf:
        for rel,h in changed.items():
            data=(HERE/rel).read_bytes()
            # Mutable status may advance; the actual archived bytes determine its hash.
            changed[rel]=hashlib.sha256(data).hexdigest();info=tarfile.TarInfo(rel);info.size=len(data);tf.addfile(info,io.BytesIO(data))
        data=json.dumps(dict(at=time.time(),files=changed,incremental=True)).encode();info=tarfile.TarInfo('BACKUP_MANIFEST.json');info.size=len(data);tf.addfile(info,io.BytesIO(data))
    with tarfile.open(archive) as tf:
        for rel,h in changed.items():assert hashlib.sha256(tf.extractfile(rel).read()).hexdigest()==h
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    remote='/workspace/2026iclr_private_consistency/random_pairwise_v3_multijudge_20261108/backups/'+archive.name
    script="""
from pathlib import Path
import sys,hashlib,tarfile,json
p=Path('REMOTE');p.parent.mkdir(parents=True,exist_ok=True);data=sys.stdin.buffer.read()
assert hashlib.sha256(data).hexdigest()=='SHA';p.write_bytes(data)
with tarfile.open(p) as tf:
 m=json.load(tf.extractfile('BACKUP_MANIFEST.json'))
 for rel,h in m['files'].items():assert hashlib.sha256(tf.extractfile(rel).read()).hexdigest()==h
print(json.dumps(dict(path=str(p),sha256='SHA',files=len(m['files']),verified=True)))
""".replace('REMOTE',remote).replace('SHA',sha)
    with archive.open('rb') as handle:r=subprocess.run(SSH+['python3 -c '+shlex.quote(script)],stdin=handle,capture_output=True,text=True,timeout=180)
    if r.returncode:raise RuntimeError('Incremental multi-judge backup failed '+r.stderr[-300:])
    previous.update(changed);atomic(HERE/'BACKUP_INDEX.json',previous)
    atomic(HERE/'BACKUP_STATUS.json',dict(at=time.time(),archive=str(archive),sha256=sha,remote=json.loads(r.stdout),incremental=True,total_files_indexed=len(previous)))


class AdoptedProcess:
    def __init__(self,pid):self.pid=pid
    def poll(self):
        result=subprocess.run(['ps','-p',str(self.pid),'-o','stat='],capture_output=True,text=True)
        return None if result.stdout.strip() and not result.stdout.strip().startswith('Z') else 0
    def wait(self,timeout=45):
        end=time.time()+timeout
        while self.poll() is None and time.time()<end:time.sleep(.2)
        if self.poll() is None:raise subprocess.TimeoutExpired('adopted process',timeout)


class AdoptedProcess:
    def __init__(self,pid):self.pid=pid
    def poll(self):
        result=subprocess.run(['ps','-p',str(self.pid),'-o','stat='],capture_output=True,text=True)
        return None if result.stdout.strip() and not result.stdout.strip().startswith('Z') else 0
    def wait(self,timeout=45):
        end=time.time()+timeout
        while self.poll() is None and time.time()<end:time.sleep(.2)
        if self.poll() is None:raise subprocess.TimeoutExpired('adopted process',timeout)


def watch():
    manifest=verify();lock=(HERE/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sync();children={};state=dict(pid=os.getpid(),at=time.time(),errors=[],phase='running',deadline=manifest['deadline'])
    for judge in ['glm','deepseek']:
        adoption=read(HERE/'RESUME_ADOPTION.json',{})
        if read(HERE/(judge.upper()+'_QUOTA_BLOCK.json'),{}).get('paused_new_requests'):
            state.setdefault('blocked_judges',{})[judge]=('Official account1113: insufficient balance/resource package; existing verdicts retained.' if judge=='glm' else 'BeeAPI account budget insufficient; existing verdicts retained; no automatic probes.')
            continue
        adopted=adoption.get('judges',{}).get(judge)
        if adopted:
            assert adopted['config']==manifest['judges'][judge],'Cannot adopt a runner with different judge parameters'
            proc=AdoptedProcess(adopted['pid'])
            if proc.poll() is None:
                children[judge]=proc;continue
        if judge=='glm' and adoption.get('glm_pid'):
            assert adoption['glm_config']==manifest['judges']['glm'],'Cannot adopt a GLM runner with different parameters'
            proc=AdoptedProcess(adoption['glm_pid'])
            if proc.poll() is None:
                children[judge]=proc;continue
        deepseek_adoption=read(HERE/'DEEPSEEK_ROUTE_ADOPTION.json',{})
        if judge=='deepseek' and deepseek_adoption.get('pid'):
            proc=AdoptedProcess(deepseek_adoption['pid'])
            if proc.poll() is None:
                children[judge]=proc;continue
        logfile=(HERE/'logs'/(judge+'.log')).open('a')
        children[judge]=subprocess.Popen([sys.executable,'-u',str(HERE/'runner.py'),judge],cwd=ROOT,stdout=logfile,stderr=subprocess.STDOUT,start_new_session=True)
    runtime=dict(controller_pid=os.getpid(),judge_pids={k:p.pid for k,p in children.items()},blocked_judges=state.get('blocked_judges',{}),deadline=manifest['deadline'],configuration_sha256=manifest['configuration_sha256'])
    atomic(HERE/'runtime.json',runtime);last_backup=0
    try:
        while time.time()<manifest['deadline']:
            count=sync()
            from analyze import main as analyze
            agreement=analyze()
            for name,p in children.items():
                if p.poll() is not None:raise RuntimeError(name+' judge exited '+str(p.returncode)+'; inspect bounded-attempt status before resuming')
                status=read(HERE/manifest['judges'][name].get('output_directory',name)/'status.json',{})
                if status.get('phase')=='needs_diagnosis':raise RuntimeError(name+' judge needs diagnosis')
            if time.time()-last_backup>=1200:
                try:backup();state.pop('backup_error',None)
                except Exception as exc:state['backup_error']=str(exc)
                last_backup=time.time()
            finished=maybe_finish(manifest)
            if finished:
                agreement=analyze();state.update(phase='complete',at=time.time(),inputs=count,coverage=agreement['coverage']);atomic(HERE/'status.json',state);break
            state.update(at=time.time(),inputs=count,coverage=agreement['coverage']);atomic(HERE/'status.json',state)
            time.sleep(30)
    except BaseException as exc:state['errors'].append(dict(at=time.time(),error=str(exc)));state['phase']='needs_diagnosis';raise
    finally:
        for p in children.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p in children.values():
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:pass
        try:
            sync()
            from analyze import main as analyze
            analyze();backup()
        except Exception as exc:state['errors'].append(dict(at=time.time(),finalization_error=str(exc)))
        state.update(at=time.time(),phase='needs_diagnosis' if state['errors'] else 'complete' if state.get('phase')=='complete' else 'original_deadline_reached');atomic(HERE/'status.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['sync','watch','backup']);a=p.parse_args()
    if a.action=='sync':print(sync())
    elif a.action=='backup':backup()
    else:watch()
