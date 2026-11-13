"""One explicitly authorized operator stop; never reconstruct an unavailable full stream."""
from pathlib import Path
import json,os,signal,time,sys,subprocess
from supervise import RUN,OP,BASE,CODE,read,atomic,alive
sys.path.insert(0,str(CODE))
from scripts.run_inventory_grid import digest
model='ouro-1.4b';unit='1d_n6_en_FREE_FORM_THEN_READY_r0'
s=read(RUN/'scheduler_state.json');slot=next(x for x in s['slots'] if x['model']==model)
active=[w for w in slot['workers'] if alive(w['pid'])];assert len(active)==1,active
w=active[0];progress=read(RUN/'workers'/(w['worker']+'.json'));assert progress['unit']==unit
assert not (RUN/'initializations'/model/(unit+'.json')).exists(),'S0 already finished; do not overwrite'
sample=read(RUN/'workers'/(w['worker']+'-request.json'));assert sample['output_tokens']>40000
assert 'alphabetical' in sample['tail'] and 'valid' in sample['tail']
control=RUN/'operator_stops'/model/(unit+'.json')
record=dict(model=model,unit=unit,reason='Repeated non-progressing arrangement checks after more than 40000 output tokens; user authorized stopping clear loops',recorded_at=time.time(),worker_progress=progress,stream_progress=sample,full_stream_available=False,evidence_scope='Diagnostic tail and received-token lower bound only; not a complete model response',configuration_sha256=read(RUN/'manifest.json')['configuration_sha256'])
control.parent.mkdir(parents=True,exist_ok=True);atomic(control,record)
cmd=Path(f'/proc/{w["pid"]}/cmdline').read_bytes().decode();assert str(OP/'run.py') in cmd
os.killpg(w['pid'],signal.SIGTERM);time.sleep(1)
assert not alive(w['pid'])
# Prevent the supervisor from restarting this worker during terminalization.
atomic(RUN/'workers'/(w['worker']+'.json'),dict(model=model,phase='worker_finished',updated_at=time.time(),pid=w['pid'],operator_stop=str(control)))
assert not (RUN/'initializations'/model/(unit+'.json')).exists()
turn=dict(role='assistant',content='',thinking=None,raw_payload=dict(finish_reason='operator_abort',manual_stop_reason='repeated_non_progress',diagnostic_only=True,full_stream_available=False,observed_output_tokens_lower_bound=sample['output_tokens'],raw_output_tail=sample['tail'],context_limit=65536,max_new_tokens=sample['budget'],prompt_tokens=sample['input_tokens']),timestamp=time.time(),token_usage={})
init=dict(status='output_dead_loop',turn=turn,configuration_sha256=record['configuration_sha256'],unit_id=unit,created_at=time.time(),operator_stop_evidence=str(control),full_stream_available=False)
init['s0_sha256']=digest(turn);atomic(RUN/'initializations'/model/(unit+'.json'),init)
# The unchanged frozen runner propagates this failed shared S0 to its five branches.
p=subprocess.run([str(BASE/'.runtime/ouro/bin/python'),str(OP/'run.py'),'--run',str(RUN),'--model',model,'--worker','ouro-1.4b-operator-terminalization','--endpoint','http://127.0.0.1:9303','--limit-units','1'],cwd=CODE,check=True)
assert (RUN/'units'/model/(unit+'.json')).exists()
print('Operator stop recorded; five dependent trajectories terminal; no completed trajectory overwritten')
