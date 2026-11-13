"""Park unfinished work under deadline constraints; never convert it into model failure."""
from pathlib import Path
import os,signal,time
from supervise import RUN,OP,read,alive,stop
import sys
sys.path.insert(0,str(RUN/'code'))
from scripts.run_inventory_grid import atomic_json
state=read(RUN/'scheduler_state.json')
for model in ['ouro-1.4b-thinking','huginn-3.5b']:
 slots=[s for s in state['slots'] if s['model']==model]
 if not slots:continue
 records=[]
 for slot in slots:
  for w in slot['workers']:
   if not alive(w['pid']):continue
   progress=read(RUN/'workers'/(w['worker']+'.json'),{})
   sample=read(RUN/'workers'/(w['worker']+'-request.json'),{})
   records.append(dict(worker=w,progress=progress,diagnostic_tail=sample,evidence_scope='Incomplete in-flight request; not a model outcome, not scoreable; last complete checkpoint is retained'))
 # Save the scheduling interruption before stopping only this task's processes.
 atomic_json(RUN/'deferred'/model/'scheduling_interruption.json',dict(model=model,reason='Full cohort cannot fit remaining generation budget; deferred to TODO',at=time.time(),workers=records,model_failure=False,configuration_sha256=read(RUN/'manifest.json')['configuration_sha256']))
 for slot in slots:
  for w in slot['workers']:stop(w['pid'])
 # Native CUDA workers can take longer than HTTP clients to leave a kernel.
 deadline=time.monotonic()+60
 while any(alive(w['pid']) for slot in slots for w in slot['workers']) and time.monotonic()<deadline:time.sleep(1)
 assert all(not alive(w['pid']) for slot in slots for w in slot['workers'])
 atomic_json(RUN/'draining'/(model+'.json'),dict(model=model,status='drained',pause_boundary='checkpoint_pause',reason='Incomplete requests interrupted for scheduling only; resume saved checkpoints later',at=time.time(),completed_units=len(list((RUN/'units'/model).glob('*.json')))))
 print(model,'parked at retained checkpoints; no failure trajectories fabricated')
