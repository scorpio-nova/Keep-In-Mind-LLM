#!/usr/bin/env python3
"""Replace only fully judged model cohorts; preserve other models and archived case links."""
from pathlib import Path
import argparse,fcntl,hashlib,json,sys,time
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent;CASE=ROOT/'visualization/cases';INDEX=CASE/'data/index.json'
from src.trajectory_store import iter_episode_records
from src.sample_tags import tag_sample
from experiments.judge_topup_v37_20260912.publish_dashboard import refresh_flags,viewing_turns,cycle_witness
from experiments.local_alignment_20260926.evaluate import PROMPT_SHA,VERSION

def read(p):return json.loads(p.read_text())
def atomic(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(value,ensure_ascii=False,indent=2));q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def publish(model):
 out=HERE/'evaluation'/model;done=read(out/'completion_audit.json');assert done['status']=='complete'
 records=read(out/'records.json');mapping=read(out/'mapping.json');source={r['meta']['episode_id']:r for r in iter_episode_records(HERE/'results',model)}
 assert len(records)==len(source)==done['planned']
 lock=(CASE/'data/publication.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 before=sha(INDEX);payload=read(INDEX)
 current=[r for r in payload['records'] if r['model']==model and r.get('lifecycle')!='archived']
 if {r['id'] for r in current}=={r['id'] for r in records}:return
 assert len(current)==len(records),(len(current),len(records))
 archive=HERE/'archive'/model;archive.mkdir(parents=True,exist_ok=True)
 if not (archive/'old_records.json').exists():atomic(archive/'old_records.json',dict(index_sha256=before,records=current,archived_at=time.time()))
 details=[]
 for row in records:
  row=dict(row);r=source[row['episode_id']];tags=tag_sample(r['meta'],r['turns'],r['status']);entry=mapping[row['id']]
  # Existing figure series distinguish replay arms, but use the same model label.
  if model=='qwen3-4b-instruct' or model=='qwen3-4b-thinking' and row['replay'] is False:row['series']=model+'_completion_20260912'
  row.update(reason=r['status'].get('reason'),generation_unfinished=row['status']!='complete',judge_pending=False,judge_unable=False,judge_skip_reason=entry.get('skip_reason'),leak=row['first_turn_leak'],revision_available=row['revision'] is not None,revision_api_called='episode_task' in entry,channel='thinking + response',observed_turns=tags['observed_model_turns'],expected_turns=tags['expected_model_turns'],s0_hash=r['meta']['s0_sha256'],s0_format_fail='s0_ack_format' in tags['format_tags'],preview=next((t.get('content','')[:500] for t in r['turns'] if t['role']=='assistant'),''),failure_reasons=[] if row['failure_category']=='scoreable' else [row['failure_category']])
  row.setdefault('s0_id','generation_s0_'+hashlib.sha256((model+row['unit']+r['meta']['s0_sha256']).encode()).hexdigest())
  row['text_chars']=sum(len(t.get('content') or '')+len(t.get('thinking') or '') for t in r['turns'])
  detail=dict(record=row,meta=r['meta'],turns=viewing_turns(r['turns']),status=r['status'],code_tags=tags,source=dict(experiment=HERE.name,source_sha256=r['source_sha256'],prefix=str((HERE/'results'/model/'episodes.jsonl').relative_to(ROOT))))
  if 'episode_task' in entry:
   s0=read(out/'verdicts'/(entry['s0_task']+'.json'));ep=read(out/'verdicts'/(entry['episode_task']+'.json'))
   assert s0['prompt_sha256']==ep['prompt_sha256']==PROMPT_SHA
   for field,task,value in [('first_turn',entry['s0_task'],s0),('following_turn',entry['episode_task'],ep),('revision',entry['episode_task'],ep)]:
    verdict=deepcopy(value['verdict']['revision'] if field=='revision' else value['verdict']['leak'][field]);verdict['evidence']=value['evidence'][field]
    key={'first_turn':'first_turn_judge','following_turn':'following_turn_judge','revision':'later_turn_judge'}[field]
    detail[key]=dict(id=task,source_task=task,kind=field,status='succeeded',detected=verdict['detected'],verdict=verdict,api_called=True,channel='thinking + response',judge_model='mimo-v2.5-pro',prompt_sha256=PROMPT_SHA,input_sha256=value['input_sha256'],protocol_version=VERSION,request_max_tokens=8192,judge_batch=str(out.relative_to(ROOT)),timestamp=value['timestamp'])
   detail['unified_judge']=dict(protocol=VERSION,first_turn_policy='shared S0 only')
   row['full_trajectory_first_turn_leak']=ep['verdict']['leak']['first_turn']['detected']
   row.update(judge_leak_task=entry['s0_task'],judge_revision_task=entry['episode_task'],judge_episode_task=entry['episode_task'])
  refresh_flags(row)
  if row['failure_category']!='scoreable' and row['failure_category'] not in row['failure_reasons']:row['failure_reasons'].append(row['failure_category'])
  if row['consistent'] is False:detail['inconsistency_witness']=cycle_witness(r['meta'],r['turns'])
  details.append(detail)
 new_ids={d['record']['id'] for d in details};old_ids={r['id'] for r in current}
 rows=[]
 for r in payload['records']:
  if r['id'] in new_ids:continue
  if r['id'] in old_ids:r=dict(r,lifecycle='archived',exclusion_reason='Superseded by uniform local alignment rerun',superseded_by=HERE.name)
  rows.append(r)
 rows.extend(d['record'] for d in details)
 assert len({r['id'] for r in rows})==len(rows)
 others=lambda rr:{r['id']:r for r in rr if r['model']!=model}
 assert others(payload['records'])==others(rows),'Unrelated model changed'
 for d in details:atomic(CASE/'data/cases'/(d['record']['id']+'.json'),d)
 for r in rows:
  if r['id'] in old_ids:
   path=CASE/'data/cases'/(r['id']+'.json');detail=read(path);detail['record']=r;atomic(path,detail)
 if sha(INDEX)!=before:raise RuntimeError('Concurrent index change: rerun scoped publication against latest data')
 payload['records']=rows
 payload['audit'].setdefault('local_alignment_20260926',{})[model]=dict(planned=len(records),configuration_sha256=read(HERE/'manifest.json')['configuration_sha256'],judge_protocol=VERSION,published_at=time.time(),archive=str(archive.relative_to(ROOT)))
 atomic(INDEX,payload)
 atomic(out/'publication.json',dict(model=model,index_before=before,index_after=sha(INDEX),published_at=time.time(),active_ids=sorted(new_ids),archived_ids=sorted(old_ids)))
 print(model,'published',len(records),'preserved other model rows')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args();publish(a.model)
