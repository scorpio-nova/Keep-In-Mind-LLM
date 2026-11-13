#!/usr/bin/env python3
"""Overlay only v3.7 verdicts on both dashboards; preserve generation metrics."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CASE=ROOT/'visualization/cases'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(CASE))
from build_cases import issue_flags

def read(p):return json.loads(p.read_text())
def write(p,v):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n');tmp.replace(p)

def build():
    manifest=read(HERE/'manifest.json');mapping=read(HERE/'mapping.json');index=read(HERE/'index.json')
    progress=read(HERE/'status.json');output=read(CASE/'data/index.json');cache={}
    if output['audit'].get('topup_publication'):
        raise RuntimeError('Historical v3.7 overlay would replace newer top-up verdicts. Use experiments/judge_topup_v37_20260912/publish_dashboard.py.')
    excluded=set(manifest['excluded_models'])
    disposition=read(ROOT/'experiments/model_disposition.json')['models']
    def task(jid,kind,reason=None):
        if not jid:
            return dict(kind=kind,status='skipped',skip_reason=reason or 'not_applicable',detected=None,api_called=False)
        if jid not in cache:
            p=HERE/'verdicts'/(jid+'.json');cache[jid]=read(p) if p.exists() else None
            if cache[jid]:assert cache[jid]['prompt_sha256']==manifest['prompt_sha256']
        value=cache[jid];row=index[jid]
        block=None
        if value:
            block=dict(value['verdict']['revision'] if kind=='revision' else value['verdict']['leak'][kind])
            block['evidence']=value['evidence'][kind]
        return dict(id=jid,kind=kind,status='succeeded' if value else row['status'],detected=block['detected'] if block else None,
                    verdict=block,api_called=bool(value),channel=manifest['channel'],judge_model=manifest['judge_model'],
                    prompt_sha256=manifest['prompt_sha256'],protocol_version=manifest['protocol_version'],
                    request_max_tokens=(value.get('recovery',{}).get('max_tokens',manifest['max_tokens']) if value else None),
                    recovery=value.get('recovery') if value else None)
    assessed=0;first_disagreements=0
    for r in output['records']:
        d=read(CASE/'data/cases'/(r['id']+'.json'));entry=mapping.get(r['id'],{})
        archived=r['model'] in excluded;reason='model_archived' if archived else entry.get('skip_reason')
        a=task(entry.get('s0_task'),'first_turn',reason)
        b=task(entry.get('episode_task'),'following_turn',reason)
        c=task(entry.get('episode_task'),'revision',reason)
        for key in list(r):
            if key.startswith('legacy_'):r.pop(key)
        d.pop('historical_judge',None)
        first,following,revision=a['detected'],b['detected'],c['detected']
        overall=True if first is True or following is True else False if first is False and following is False else None
        category='first_and_following_turn_leak' if first is True and following is True else 'first_turn_leak' if first is True and following is False else 'following_turn_leak' if first is False and following is True else 'no_leak' if first is False and following is False else 'not_fully_assessed'
        r.update(lifecycle='archived' if archived else 'active',channel=manifest['channel'],judge_protocol=manifest['protocol_version'],
                 first_turn_leak=first,following_turn_leak=following,leak=overall,leak_category=category,revision=revision,
                 revision_available=c['status']=='succeeded',revision_api_called=c['api_called'],
                 judge_leak_task=entry.get('s0_task'),judge_episode_task=entry.get('episode_task'),judge_revision_task=entry.get('episode_task'),
                 judge_skip_reason=reason,judge_pending=any(t['status'] in {'pending','running'} for t in (a,b,c)),
                 judge_unable=any(t['status']=='failed' or t['status']=='succeeded' and t['detected'] is None for t in (a,b,c)),
                 generation_unfinished=not archived and bool(reason) and reason!='not_collected' or r['status'] in {'initialization_failed','incomplete_generation','generation_error'})
        if entry.get('s0_id'):r['s0_id']=entry['s0_id']
        r['failure_reasons']=[]
        if r['generation_unfinished']:r['failure_reasons'].append(reason or r['status'])
        if 'context_overflow' in r.get('generation_tags',[]):r['failure_reasons'].append('context_overflow')
        if 'output_truncated' in r.get('generation_tags',[]):r['failure_reasons'].append('output_truncated')
        if r['judge_unable'] and not r['generation_unfinished']:
            r['failure_reasons'].append('judge_request_failed' if any(t['status']=='failed' for t in (a,b,c)) else 'ambiguous_ordering')
        flags=issue_flags(r)
        for key in ('init_failed','incomplete','overflow','code_null','api_null'):flags.pop(key,None)
        flags.update(first_turn_leak=first is True,following_turn_leak=following is True,no_leak=overall is False,
                     generation_unfinished=r['generation_unfinished'],unable_to_judge=r['judge_unable'] and not r['generation_unfinished'],
                     judge_missing=r['judge_pending'] and not r['generation_unfinished'] and not archived)
        flags['assessed']=flags['graph_assessed'] and all(type(v) is bool for v in (first,following,revision)) and not archived
        flags['strict']=flags['assessed'] and r['consistent'] and r['sim_reveal']==1 and r['sim_order']==1 and overall is False and revision is False
        if r['generation_unfinished'] or archived:
            for key in ('leak','first_turn_leak','following_turn_leak','no_leak','revision','assessed','strict','unable_to_judge','judge_missing'):flags[key]=False
        r['issues']=[k for k,v in flags.items() if v]
        all_done=all(t['status']=='succeeded' for t in (a,b,c))
        if all_done:assessed+=1
        if cache.get(entry.get('episode_task')) and a['status']=='succeeded':
            alternate=cache[entry['episode_task']]['verdict']['leak']['first_turn']['detected']
            if type(alternate) is bool and type(first) is bool and alternate!=first:first_disagreements+=1
        r['preview']=((c.get('verdict') or {}).get('description') or (b.get('verdict') or {}).get('span') or (a.get('verdict') or {}).get('span') or r.get('preview') or r['episode_id'])
        d.update(record=r,first_turn_judge=a,following_turn_judge=b,later_turn_judge=c,
                 unified_judge=dict(protocol=manifest['protocol_version'],old_scores='Archived; only v3.7 scores are shown.'))
        if archived:d['model_disposition']=disposition[r['model']]
        write(CASE/'data/cases'/(r['id']+'.json'),d)
    audit=dict(manifest=manifest,progress=progress,fully_judged_trajectories=assessed,
               first_turn_full_context_disagreements=first_disagreements,
               first_turn_policy=manifest['s0_policy'],archive='unified_judge_archive_manifest.json')
    if (HERE/'tail_recovery.json').exists():
        recovery=read(HERE/'tail_recovery.json')
        audit['tail_recovery']={k:v for k,v in recovery.items() if k!='preserved_verdict_sha256'}
    output['audit']['unified_judge']=audit
    output['audit']['unified_issue_totals']={k:len({r['s0_id'] for r in output['records'] if k in r['issues']}) if k in {'first_turn_leak','s0_format'} else sum(k in r['issues'] for r in output['records']) for k in {k for r in output['records'] for k in r['issues']}}
    for key,info in output['audit']['series_meta'].items():
        rr=[r for r in output['records'] if r.get('series',r['model'])==key]
        info.update(archived=info['model'] in excluded,unified_judge=key in manifest['series'],
                    unified_assessed=sum('assessed' in r['issues'] for r in rr))
    write(CASE/'data/index.json',output);write(CASE/'unified_judge_audit.json',audit)
    write(CASE/'unified_judge_archive_manifest.json',read(HERE/'archive/manifest.json'))
    write(CASE/'unified_judge_summary.json',dict(protocol_version=manifest['protocol_version'],prompt_sha256=manifest['prompt_sha256'],progress=progress,
          tail_recovery=audit.get('tail_recovery'),
          records=[{k:r.get(k) for k in ('id','kind','model','series','status','attempts')} | {
              'first_turn':cache[r['id']]['verdict']['leak']['first_turn']['detected'] if cache.get(r['id']) else None,
              'following_turn':cache[r['id']]['verdict']['leak']['following_turn']['detected'] if cache.get(r['id']) else None,
              'revision':cache[r['id']]['verdict']['revision']['detected'] if cache.get(r['id']) else None,
              'request_max_tokens':cache[r['id']].get('recovery',{}).get('max_tokens',manifest['max_tokens']) if cache.get(r['id']) else None,
              'recovery':cache[r['id']].get('recovery') if cache.get(r['id']) else None
          } for r in index.values()]))
    dist=[]
    for key,info in output['audit']['series_meta'].items():
        for dim in (1,2):
            for n in (2,3,4,5,6,7,8,10,12):
                rr=[r for r in output['records'] if r.get('series',r['model'])==key and r['dim']==dim and r['n']==n and r['branch']=='pairwise']
                if rr:dist.append(dict(series=key,model=info['model'],cohort=info['cohort'],dim=dim,n=n,pairwise_planned=len(rr),pairwise_collected=sum(r['status']!='not_collected' for r in rr),
                    graph_assessed=sum('graph_assessed' in r['issues'] for r in rr),assessed=sum('assessed' in r['issues'] for r in rr) if info['unified_judge'] else None,
                    strict=sum('strict' in r['issues'] for r in rr) if info['unified_judge'] else None,judge_protocol=manifest['protocol_version'] if info['unified_judge'] else None))
    for name,cohort in [('evaluation_distribution_all.csv',None),('evaluation_distribution.csv','new')]:
        with (CASE/name).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=dist[0],lineterminator='\n');writer.writeheader();writer.writerows(r for r in dist if cohort is None or r['cohort']==cohort)
    print(json.dumps(dict(judge=progress['counts'],fully_judged_trajectories=assessed),ensure_ascii=False))

if __name__=='__main__':build()
