#!/usr/bin/env python3
"""Rebuild viewing aggregates from the current index without restoring old cohorts."""
from pathlib import Path
from collections import Counter
import fcntl,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent;VIS=ROOT/'visualization';CASE=VIS/'cases'
from experiments.local_alignment_20260926.publish import read,atomic,sha
from scripts.build_visualization import update_audit,write_distribution
from scripts.build_dashboard_view import build as build_view,build_offline,render_overview
from visualization.cases.build_orderings import build as build_orderings

def main():
 lock=(CASE/'data/publication.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 paths=[CASE/'data/index.json',ROOT/'experiments/recurrent720_20260908/dashboard_data.json',CASE/'unified_judge_summary.json',CASE/'unified_judge_audit.json']
 fingerprints={p:sha(p) for p in paths};payload,main,summary,unified=map(read,paths)
 rows=payload['records'];active=[r for r in rows if r.get('lifecycle')!='archived'];active_ids={r['id'] for r in active}
 models=[];jobs=summary['records']
 for out in sorted((HERE/'evaluation').glob('*')):
  if not (out/'publication.json').exists():continue
  publication=read(out/'publication.json')
  assert set(publication['active_ids'])<=active_ids,'Published model replaced by another batch; review before refreshing'
  model=publication['model'];index=read(out/'index.json');assert all(j['status']=='succeeded' for j in index.values())
  archive=HERE/'archive'/model/'old_judge_summary.json'
  if not archive.exists():atomic(archive,[j for j in jobs if j['model']==model])
  jobs=[j for j in jobs if j['model']!=model]
  for jid,j in index.items():
   value=read(out/'verdicts'/(jid+'.json'))['verdict']
   jobs.append({k:j[k] for k in ['id','kind','model','series','status','attempts']}|dict(first_turn=value['leak']['first_turn']['detected'],following_turn=value['leak']['following_turn']['detected'],revision=value['revision']['detected'],request_max_tokens=8192,judge_batch=str(out.relative_to(ROOT))))
  models.append(model)
 assert models,'No completed model published'
 assert len({j['id'] for j in jobs})==len(jobs)
 active_tasks={r[k] for r in active for k in ['judge_leak_task','judge_episode_task'] if r.get(k)}
 assert active_tasks<={j['id'] for j in jobs},'Missing active judgment evidence'
 progress=dict(status='complete',total=len(jobs),counts=dict(Counter(j['status'] for j in jobs)),updated_at=time.time(),models={m:dict(Counter(j['status'] for j in jobs if j['model']==m)) for m in {j['model'] for j in jobs}},execution_fields_scope='Published retained judge jobs across cohorts; active task count is recorded separately.',active_tasks=len(active_tasks))
 summary.update(records=jobs,progress=progress)
 unified.update(progress=progress,fully_judged_trajectories=sum(bool(r.get('judge_episode_task')) for r in active),first_turn_full_context_disagreements=sum(isinstance(r.get('full_trajectory_first_turn_leak'),bool) and r['full_trajectory_first_turn_leak']!=r.get('first_turn_leak') for r in active))
 unified['manifest'].update(retained_planned=len(active),eligible_trajectories=unified['fully_judged_trajectories'],counts=dict(Counter(j['kind'] for j in jobs)))
 unified['local_alignment_20260926']=dict(models=models,active_judge_tasks=len(active_tasks),updated_at=time.time())
 payload['audit']['unified_judge']=unified
 update_audit(payload['audit'],active)
 payload['audit'].update(trajectories=len(rows),active_trajectories=len(active),archived_trajectories=len(rows)-len(active))
 old={r['id']:r for r in main['records']}
 main['records']=[{**old.get(r['id'],{}),**r,'transcript':'cases/index.html#case='+r['id'],'cot_leak':None,'cot_revision':None} for r in rows]
 main['visualization']=dict(main.get('visualization',{}),case_count=len(rows),active_count=len(active),protocols=payload['audit']['protocols'],judge_updated_at=progress['updated_at'])
 main['expected_new']=sum(r['cohort']=='new' for r in active)
 for p,digest in fingerprints.items():assert sha(p)==digest,'Concurrent source change: '+str(p)
 for p,value in zip(paths,[payload,main,summary,unified]):atomic(p,value)
 atomic(CASE/'audit.json',payload['audit']);write_distribution(active)
 output=build_orderings(CASE);assert not output['audit']['score_mismatches']
 build_view(VIS);build_offline(VIS);render_overview(VIS)
 atomic(HERE/'dashboard_refresh.json',dict(updated_at=time.time(),models=models,index_sha256=sha(paths[0]),active=len(active),archived=len(rows)-len(active),metric_mismatches=0))
 print('Dashboard refreshed:',models,len(active),'active trajectories')

if __name__=='__main__':main()
