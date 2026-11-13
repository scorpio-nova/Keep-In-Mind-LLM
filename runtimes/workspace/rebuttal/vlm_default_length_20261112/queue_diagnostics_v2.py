"""Memory-aware diagnostic queue; existing healthy model workers stay alive."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time
from launch_qwen import ROOT,PYTHON,environment
from qwen_prepare import save

def read(name):
    p=ROOT/name
    return json.loads(p.read_text()) if p.exists() else {}

def alive(pid):
    p=Path('/proc')/str(pid)/'cmdline'
    return p.exists() and str(ROOT).encode() in p.read_bytes() and b'run_qwen.py' in p.read_bytes()

def done(label):return read(label+'_PROGRESS.json').get('status')=='completed'

def main():
    lock=(ROOT/'diagnostics_v2.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read('CHECKPOINT_QUALIFICATION.json').get('passed')
    assert not (ROOT/'DIAGNOSTICS_V2_STATUS.json').exists(),'Inspect previous queue; never duplicate'
    existing=read('base8_diagnostics_LAUNCH.json')
    workers={'base8':dict(pid=existing.get('pid'),adopted_existing_worker=True)}
    running={};finished={};failed={};attempted=set()
    while len(finished)+len(failed)<2:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
        usage={int(line.split(',')[0]):int(line.split(',')[1]) for line in raw.splitlines()}
        for key,gpus in [('base8',[3,4]),('base32',[0,1,2,5])]:
            if key in finished or key in failed:continue
            label=key+'_diagnostics'
            if done(label):finished[key]=dict(status='completed',at=time.time());continue
            if key in running:
                child,log=running[key]
                code=child.poll()
                if code is None:continue
                log.close();del running[key]
                record=dict(exit_code=code,at=time.time())
                save(ROOT/(label+'_V2_EXIT.json'),record)
                (finished if code==0 else failed)[key]=record
                continue
            if key=='base8' and alive(workers['base8'].get('pid')):continue
            if key=='base8' and key not in attempted:
                # The old worker gets to finish normally. Only infrastructure OOM
                # permits a more widely sharded continuation automatically.
                errors=list((ROOT/'results/base8').glob('*diagnostics_error.json'))
                if not errors:
                    failed[key]=dict(reason='Existing diagnostic worker exited without completion or resource error; inspect evidence.');continue
                if not any('out of memory' in json.loads(p.read_text()).get('error','').lower() for p in errors):
                    failed[key]=dict(reason='Existing worker has a non-resource error; needs inspection.');continue
            if key=='base32' and not all(done(n) for n in ['base32_primary','gemma31','ministral14']):continue
            if not all(usage.get(g,999999)<500 for g in gpus):continue
            command=[PYTHON,'-u',str(ROOT/'run_qwen.py'),'--model',key,'--stage','diagnostics']
            log=(ROOT/'logs'/(label+'_v2.log')).open('ab')
            child=subprocess.Popen(command,env=environment(gpus,True),stdout=log,stderr=subprocess.STDOUT,
                  stdin=subprocess.DEVNULL,start_new_session=True)
            running[key]=(child,log);attempted.add(key)
            workers[key]=dict(pid=child.pid,gpus=gpus,at=time.time(),command=command)
            save(ROOT/(label+'_V2_LAUNCH.json'),workers[key])
        save(ROOT/'DIAGNOSTICS_V2_STATUS.json',dict(status='running',at=time.time(),pid=os.getpid(),
            workers=workers,finished=finished,failed=failed,
            rule='8B existing worker stays alive; resume only resource OOM on 2 balanced GPUs. 32B diagnostics start on 4 balanced GPUs after all primary/new-family work completes.'))
        if len(finished)+len(failed)<2:time.sleep(20)
    save(ROOT/'DIAGNOSTICS_V2_STATUS.json',dict(status='finished_with_errors' if failed else 'completed',
          at=time.time(),workers=workers,finished=finished,failed=failed))

if __name__=='__main__':main()
