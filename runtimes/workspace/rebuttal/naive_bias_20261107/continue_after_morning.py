"""Continue authorized work after the nine-hour report; same GPU deadline."""
from pathlib import Path
import fcntl
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def launch_when_unlocked(lockpath, command, logfile):
    end=time.time()+600
    while time.time()<end:
        with lockpath.open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(lock,fcntl.LOCK_UN)
                return subprocess.Popen(command,cwd=ROOT,stdout=logfile.open('a'),stderr=subprocess.STDOUT,start_new_session=True).pid
            except BlockingIOError:time.sleep(5)
    raise RuntimeError('Existing worker lock remains held; refusing duplicate launch')


def main():
    lock=(HERE/'morning_continuation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rt=json.loads((HERE/'overnight_runtime.json').read_text())
    while time.time()<rt['target_report_at']+10:time.sleep(min(10,rt['target_report_at']+10-time.time()))
    deadline=1794228649.461909
    rt=json.loads((HERE/'overnight_runtime.json').read_text());rt['background_until']=deadline
    (HERE/'overnight_runtime.json').write_text(json.dumps(rt,indent=2)+'\n')
    result=dict(at=time.time(),original_gpu_deadline=deadline)
    for batch,entry,key in [('v2_judge_v26pro','overnight.py','judge_production_pid'),('v2_judge_v26pro_recovery32k','judge_recovery32k.py','judge_recovery32k_pid')]:
        command=[sys.executable,'-u',str(HERE/entry),'judge','--concurrency','20' if batch=='v2_judge_v26pro' else '8','--deadline',str(deadline)]
        result[key]=launch_when_unlocked(HERE/batch/'runner.lock',command,HERE/(entry+'.continuation.log'))
    result['night_local_pid']=launch_when_unlocked(HERE/'night_local.lock',[sys.executable,'-u',str(HERE/'night_local.py')],HERE/'night_local.continuation.log')
    keep=subprocess.Popen(['/usr/bin/caffeinate','-i','-t',str(max(1,int(deadline-time.time())))],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    result['caffeinate_pid']=keep.pid
    # Existing runner data remains authoritative; preserve the report timestamp.
    rt=json.loads((HERE/'overnight_runtime.json').read_text());rt.update(result)
    (HERE/'overnight_runtime.json').write_text(json.dumps(rt,indent=2)+'\n')
    (HERE/'MORNING_CONTINUATION.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
