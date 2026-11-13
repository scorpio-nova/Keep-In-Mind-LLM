"""Audited operator abort of one repeatedly non-progressing query, without resampling."""
from pathlib import Path
from dataclasses import asdict
import argparse,fcntl,json,os,signal,sys,time
from supervise import RUN,OP,CODE,read,alive
sys.path.insert(0,str(CODE))
from scripts.run_inventory_grid import atomic_json,episode_id
from src.trajectory_store import write_episode_record
from src.runner import Turn
p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True);args=p.parse_args()
dpath=RUN/'long_request_diagnostics'/args.diagnostic;d=read(dpath);model=d['model'];unit_id=d['unit'];worker=d['worker']
assert d['snapshots'][-1]['at']-d['snapshots'][0]['at']>=600
state=read(RUN/'scheduler_state.json');slot=next(s for s in state['slots'] if any(w['worker']==worker for w in s.get('workers',[])));w=next(w for w in slot['workers'] if w['worker']==worker)
x=read(RUN/'workers'/(worker+'-request.json'));wp=read(RUN/'workers'/(worker+'.json'))
assert wp['unit']==unit_id and x['output_tokens']>=20000
assert x['input_tokens']==d['prompt_tokens'] and x['budget']==d['budget']
assert x['output_tokens']>=d['snapshots'][-1]['output_tokens']
m=read(RUN/'manifest.json');unit=next(u for u in m['units'] if u['id']==unit_id);init=read(RUN/'initializations'/model/(unit_id+'.json'));assert init['status']=='complete'
terminal={'complete','incomplete_generation','initialization_failed','output_dead_loop','context_overflow'}
current=None
for replay in m['arms'][model]:
 for branch in unit['branches']:
  eid=episode_id(model,unit,branch,replay);saved=read(RUN/'checkpoints'/model/(eid+'.json'))
  if not saved or saved['status']['status'] not in terminal:current=(replay,branch,eid,saved);break
 if current:break
assert current
replay,branch,eid,saved=current
expected_saved=saved
if saved is None:
 # The first in-flight query has no checkpoint; recover branch-independent metadata from this exact shared unit.
 siblings=[read(path) for path in (RUN/'checkpoints'/model).glob('*.json')]
 template=next(x for x in siblings if x['meta']['unit_id']==unit_id and x['meta']['configuration_sha256']==m['configuration_sha256'])
 meta=dict(template['meta'],episode_id=eid,branch=branch['branch'],query_order=branch['query_order'],queries=branch['queries'],replay_thinking=replay,expected_query_turns=len(branch['prompts']))
 assert meta['s0_sha256']==init['s0_sha256']
 saved=dict(meta=meta,turns=[asdict(Turn('user',unit['initial_prompt'])),init['turn']],status=dict(status='running',completed_query_turns=0))
q=saved['status']['completed_query_turns'];assert q<len(branch['prompts'])
assert alive(w['pid']) and str(OP/'run.py') in Path(f'/proc/{w["pid"]}/cmdline').read_bytes().decode()
control=RUN/'operator_stops'/model/(eid+'.json')
atomic_json(control,dict(model=model,unit=unit_id,episode_id=eid,query_index=q,reason='Operator-confirmed repeated non-progressing candidate checks over >=10 minutes',timestamp=time.time(),diagnostic=d,stream_progress=x,full_stream_available=False,configuration_sha256=m['configuration_sha256']))
os.killpg(w['pid'],signal.SIGTERM);time.sleep(.2);assert not alive(w['pid'])
lock=(RUN/'locks'/model/(unit_id+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert read(RUN/'checkpoints'/model/(eid+'.json'))==expected_saved,'Checkpoint changed; stop rather than overwrite'
raw=dict(finish_reason='operator_abort',manual_stop_reason='repeated_non_progress',diagnostic_only=True,full_stream_available=False,observed_output_tokens_lower_bound=x['output_tokens'],raw_output_tail=x['tail'],context_limit=x['input_tokens']+x['budget'],max_new_tokens=x['budget'],prompt_tokens=x['input_tokens'])
saved['turns'] += [asdict(Turn('user',branch['prompts'][q])),asdict(Turn('assistant','',raw_payload=raw,timestamp=time.time(),token_usage={}))]
saved['status'].update(status='output_dead_loop',reason='Operator-confirmed repetitive query; only diagnostic tail retained for interrupted stream',completed_query_turns=q,operator_stop_evidence=str(control),updated_at=time.time())
write_episode_record(RUN/'results',model,eid,saved['meta'],saved['turns'],saved['status']);atomic_json(RUN/'checkpoints'/model/(eid+'.json'),saved)
atomic_json(RUN/'workers'/(worker+'.json'),dict(wp,phase='operator_stopped',operator_stop_evidence=str(control),updated_at=time.time()))
print(json.dumps(dict(model=model,episode_id=eid,query_index=q,status='output_dead_loop',observed_tokens=x['output_tokens'])))
