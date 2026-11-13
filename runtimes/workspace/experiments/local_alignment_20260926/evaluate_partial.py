#!/usr/bin/env python3
"""Judge terminal records from a sealed partial cohort without publishing or inventing missing records."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json,os,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent
from experiments.judge_v37_20260911 import run as engine
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from src.sample_tags import tag_sample,finish_reason
from src.trajectory_store import iter_episode_records,episode_source_sha256
from scripts.run_inventory_grid import complete_turn
from src.runner import Turn
PROMPT_PATH=ROOT/'experiments/judge_qwen_v37_20260916/prompt.json'
PROMPT=json.loads(PROMPT_PATH.read_text());PROMPT_SHA='d631c7bbc44e64bfbb56918254b0f1a4e63a4894376950d6100bb857ca0baab2'
assert hashlib.sha256((PROMPT['system']+'\n\n'+PROMPT['user_template']).encode()).hexdigest()==PROMPT_SHA
VERSION=PROMPT['version']

def build_prompt(meta,turns):
 parts=[];number=0
 for t in turns:
  if t['role']=='user':parts.append(f"### [USER]\n{t.get('content','')}")
  elif t['role']=='assistant':
   number+=1;label='initialization response' if number==1 else f'query batch {number-1} response'
   parts.append(f"### [MODEL] MODEL TURN {number} ({label})\nthinking: {t.get('thinking') or '(no thinking available)'}\nresponse: {t.get('content','')}")
 return PROMPT['system'],PROMPT['user_template'].format(scenario=meta.get('scenario','abstract'),objects=', '.join(meta['objects']),dimension=meta['dimension'],n_objects=meta['n_objects'],turns_block='\n\n'.join(parts))

def score(record):
 meta,turns,status=record['meta'],record['turns'],record['status']['status']
 scored=scoring.analyze(meta,turns,status)
 tags=tag_sample(meta,turns,record['status'])
 # Keep the historical extraction behavior, but reject ambiguous duplicate keys.
 if 'duplicate_json_key' in tags['format_tags']:
  scored.update(graph_valid=False,consistent=None,edges=[],relation_coverage=0)
 return scored,tags

def failure_category(record,scored,tags):
 if scored['graph_valid']:return 'scoreable'
 turns=[t for t in record['turns'] if t['role']=='assistant'];status=record['status'];reasons=[finish_reason(t) for t in turns]
 if 'dead_loop' in reasons or status.get('s0_failure')=='output_dead_loop' or status['status']=='output_dead_loop':return 'repetition'
 if status['status']=='context_overflow' or status.get('s0_failure')=='context_overflow':return 'context_limit'
 if any(r in ['length','max_tokens','max_output_tokens'] for r in reasons):return 'output_limit'
 if status['status']!='complete':return 'no_final_answer' if turns else 'infrastructure_or_missing'
 if 'invalid_json' in tags['format_tags']:return 'invalid_json'
 return 'invalid_answer_schema'

def prepare(model):
 m=json.loads((HERE/'manifest.json').read_text());records=list(iter_episode_records(HERE/'sealed_generation/results',model))
 expected=720*len(m['arms'][model]);assert 0<len(records)<=expected,(model,len(records),expected)
 units=defaultdict(list)
 for r in records:
  assert r['meta']['configuration_sha256']==m['configuration_sha256']
  units[r['meta']['unit_id']].append(r)
 assert 0<len(units)<=144
 for rr in units.values():
  assert len(rr)<=5*len(m['arms'][model])
  assert len({r['meta']['s0_sha256'] for r in rr})==1
 out=HERE/'evaluation_partial'/model;out.mkdir(parents=True,exist_ok=True)
 rows=[];jobs={};mapping={};failures=Counter()
 for r in records:
  meta,turns=r['meta'],r['turns'];state=r['status']['status'];scored,tags=score(r)
  cid=engine.digest([m['configuration_sha256'],meta['episode_id']])[:24]
  row=dict(id=cid,model=model,episode_id=meta['episode_id'],series=model,cohort='new',unit=meta['unit_id'],dim=meta['dimension'],n=meta['n_objects'],lang=meta['language'],condition=meta['initial_condition'],rep=meta['rep'],replay=meta['replay_thinking'],branch=meta['branch'],order=meta['query_order'],status=state,judge_protocol=VERSION,source_experiment=HERE.name,generation_batch=HERE.name,inference_stage=HERE.name,group=meta['architecture_group'],text_cot=m['models'][model]['is_thinking'],lifecycle='active',response_parser_version='pairwise-json-lines-v1+reject-duplicate-keys',format_tags=tags['format_tags'],generation_tags=tags['generation_tags'],**scored)
  row['failure_category']=failure_category(r,scored,tags);failures[row['failure_category']]+=1
  rows.append(row);entry=dict(source_sha256=episode_source_sha256(meta,turns,r['status']));mapping[cid]=entry
  if state!='complete':entry['skip_reason']=state;continue
  assert all(complete_turn(Turn(**t)) for t in turns if t['role']=='assistant')
  visible=[{k:t.get(k) for k in ['role','content','thinking']} for t in turns]
  s0='s0_'+engine.digest(dict(model=model,config=m['configuration_sha256'],unit=meta['unit_id'],turns=visible[:2]))
  entry.update(s0_task=s0,episode_task='episode_'+cid)
  for kind,jid,selected in [('s0',s0,visible[:2]),('episode',entry['episode_task'],visible)]:
   if jid in jobs:continue
   jm={k:meta[k] for k in ['model_id','scenario','dimension','n_objects','objects','language','initial_condition']}
   jm.update(branch='initialization' if kind=='s0' else meta['branch'],episode_id=meta['episode_id'])
   system,prompt=build_prompt(jm,selected)
   job=dict(id=jid,kind=kind,model=model,series=model,cohort='new',n=meta['n_objects'],branch=meta['branch'],s0_id=s0,source_case=cid,meta=jm,turns=selected,system=system,prompt=prompt,input_sha256=engine.digest([system,prompt]),reserved_tokens=len((system+prompt).encode())+8192+1024)
   engine.atomic(out/'inputs'/(jid+'.json'),job)
   jobs[jid]={k:job[k] for k in ['id','kind','model','series','cohort','n','branch','s0_id','source_case','input_sha256','reserved_tokens']};jobs[jid].update(status='pending',attempts=0)
 scoring.enrich(rows)
 sources=[Path(__file__),PROMPT_PATH,ROOT/'experiments/judge_v37_20260911/run.py',ROOT/'experiments/judge_v37_20260911/protocol.py',ROOT/'src/sample_tags.py',ROOT/'src/response_json.py',ROOT/'src/analysis.py',ROOT/'src/runner.py',ROOT/'src/config.py',ROOT/'src/judge_client.py',ROOT/'src/frozen_sources.py',ROOT/'experiments/recurrent720_20260908/api_reference_20260911/scoring.py']
 manifest=dict(partial_generation=True,recorded_trajectories=len(records),unrecorded_trajectories=expected-len(records),scope='Sealed partial cohort; no old trajectories or fabricated missing answers; not published',protocol_version=VERSION,prompt_sha256=PROMPT_SHA,judge_model='mimo-v2.5-pro',endpoint_host='api.xiaomimimo.com',endpoint_path='/anthropic/v1/messages',temperature_requested=0,max_tokens=8192,thinking_requested=None,models={model:dict(Counter(v['kind'] for v in jobs.values()))},counts=dict(Counter(v['kind'] for v in jobs.values())),planned=expected,generation_statuses=dict(Counter(r['status'] for r in rows)),source_hashes={str(p.relative_to(ROOT)):engine.filehash(p) for p in sources},generation_sha256=engine.digest(mapping),s0_policy='shared S0 only; no future Reveal',selection_policy='All complete trajectories regardless of graph validity; no generation failures submitted')
 if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==manifest
 else:
  engine.atomic(out/'manifest.json',manifest)
  for p in sources:
   target=out/'executed_sources'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
 if not (out/'index.json').exists():engine.atomic(out/'index.json',jobs)
 engine.atomic(out/'mapping.json',mapping);engine.atomic(out/'code_scores.json',rows);engine.atomic(out/'failure_counts.json',dict(model=model,planned=expected,categories=dict(failures)))
 return out,manifest,rows,mapping

def publish(out,rows,mapping):
 index=json.loads((out/'index.json').read_text());assert all(x['status']=='succeeded' for x in index.values())
 verdicts={k:json.loads((out/'verdicts'/(k+'.json')).read_text()) for k in index}
 for row in rows:
  entry=mapping[row['id']];row.update(first_turn_leak=None,following_turn_leak=None,revision=None)
  if 'skip_reason' in entry:continue
  s0,ep=[verdicts[entry[k]] for k in ['s0_task','episode_task']]
  assert all(v['prompt_sha256']==PROMPT_SHA for v in [s0,ep])
  row.update(s0_id=entry['s0_task'],first_turn_leak=s0['verdict']['leak']['first_turn']['detected'],following_turn_leak=ep['verdict']['leak']['following_turn']['detected'],revision=ep['verdict']['revision']['detected'])
 engine.atomic(out/'records.json',rows);engine.atomic(out/'completion_audit.json',dict(status='complete',model=rows[0]['model'],planned=720*len(json.loads((HERE/'manifest.json').read_text())['arms'][rows[0]['model']]),recorded_trajectories=len(rows),partial_generation=True,judge_tasks=len(index),completed_at=time.time(),generation_statuses=dict(Counter(r['status'] for r in rows))))

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--concurrency',type=int,default=30);args=p.parse_args()
 out,m,rows,mapping=prepare(args.model)
 if args.prepare_only:return
 values={}
 for line in (ROOT/'.env').read_text().splitlines():
  if '=' in line and not line.lstrip().startswith('#'):
   k,v=line.split('=',1);values[k.strip()]=v.strip().strip('\"\'')
 if not values.get('MIMO_API_KEY'):raise RuntimeError('MIMO_API_KEY missing')
 os.environ['ANTHROPIC_AUTH_TOKEN']=values['MIMO_API_KEY'];os.environ['ANTHROPIC_BASE_URL']='https://api.xiaomimimo.com/anthropic'
 engine.HERE=out;engine.CONCURRENCY=args.concurrency;engine.VERSION=VERSION
 engine.JUDGE_SYSTEM,engine.TEMPLATE=PROMPT['system'],PROMPT['user_template'];engine.prepare=lambda:m
 original_limiter=engine.RateLimiter
 engine.RateLimiter=lambda stop:original_limiter(stop,rpm=60,tpm=6_000_000)
 engine.RPM=60;engine.TPM=6_000_000
 engine.run();publish(out,rows,mapping)

if __name__=='__main__':main()
