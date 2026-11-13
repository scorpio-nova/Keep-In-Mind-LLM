"""Let current task units finish; hold unstarted units so workers exit cleanly."""
from pathlib import Path
import argparse,fcntl,json,time
from supervise import RUN,read,atomic,alive
p=argparse.ArgumentParser();p.add_argument('--model',required=True);args=p.parse_args();model=args.model
m=read(RUN/'manifest.json');held=[];busy=[]
for unit in m['units']:
 path=RUN/'locks'/model/(unit['id']+'.lock');path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a')
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);held.append(f)
 except BlockingIOError:busy.append(unit['id']);f.close()
folder=RUN/'draining';folder.mkdir(exist_ok=True);marker=folder/(model+'.json')
status=dict(model=model,status='draining',started_at=time.time(),inflight_units=busy,held_units=len(held))
atomic(marker,status);print(json.dumps(status),flush=True)
while True:
 s=read(RUN/'scheduler_state.json');slots=[x for x in s['slots'] if x['model']==model]
 if not slots or s['status']!='running':break
 workers=[w for x in slots for w in x['workers']]
 if workers and all(not alive(w['pid']) and read(RUN/'workers'/(w['worker']+'.json'),{}).get('phase')=='worker_finished' for w in workers):
  status.update(status='drained',finished_at=time.time(),completed_units=len(list((RUN/'units'/model).glob('*.json'))));atomic(marker,status);print(json.dumps(status),flush=True);break
 time.sleep(5)
