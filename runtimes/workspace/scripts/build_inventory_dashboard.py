#!/usr/bin/env python3
"""Offline, coverage-aware dashboard for the frozen recurrent-model grid."""
from __future__ import annotations
import argparse
import fcntl
from collections import Counter,defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_inventory_grid import read_json,atomic_json,episode_id,TERMINAL,digest
from src.config import ModelSpec
from src.analysis import consistent,reveal_to_edges,random_baseline_consistent
from src.sample_tags import acknowledgement_format
from src.trajectory_store import iter_episode_records

def parse_answer(text,branch,queries,objects,dim):
    """Require complete, uniquely mapped, legal relations; never score empty graphs."""
    from src.sample_tags import decode_answer
    data,tags=decode_answer(text,branch)
    exact='json_surrounding_text' not in tags and 'invalid_json' not in tags
    if branch=='reveal':
      fields=['x_order_left_to_right']+(['y_order_bottom_to_top'] if dim==2 else [])
      valid=isinstance(data,dict) and all(isinstance(data.get(f),list) and len(data[f])==len(objects)
                 and all(isinstance(x,str) for x in data[f]) and set(data[f])==set(objects) for f in fields)
      if not valid:return {'valid':False,'exact_json':exact,'edges':[],'coverage':0,'nontrivial':None}
      parsed={'x':data[fields[0]]}
      if dim==2:parsed['y']=data[fields[1]]
      ordered=sorted(objects);nontrivial=len(objects)<=2 or all(data[f] not in [ordered,list(reversed(ordered))] for f in fields)
      if dim==2 and len(objects)>2:nontrivial=nontrivial and parsed['x'] not in [parsed['y'],list(reversed(parsed['y']))]
      return {'valid':True,'exact_json':exact,'edges':reveal_to_edges(parsed,objects,dim),'coverage':1,'nontrivial':nontrivial}
    expected={q['query_id']:q for q in queries};allowed={'LEFT','RIGHT'} if dim==1 else {'NW','NE','SW','SE'}
    if not isinstance(data,list):return {'valid':False,'exact_json':exact,'edges':[],'coverage':0}
    counts=Counter(x.get('query_id') for x in data if isinstance(x,dict) and isinstance(x.get('query_id'),str))
    good={x['query_id']:x['relation'] for x in data if isinstance(x,dict) and isinstance(x.get('query_id'),str)
          and x['query_id'] in expected and isinstance(x.get('relation'),str) and x['relation'] in allowed and counts[x['query_id']]==1}
    valid=len(data)==len(expected) and len(good)==len(expected) and bool(expected)
    edges=[(q['object_a'],q['object_b'],good[qid]) for qid,q in expected.items() if qid in good]
    return {'valid':valid,'exact_json':exact,'edges':edges,'coverage':len(good)/len(expected) if expected else 0}

def analyze(meta,turns,status):
    assistants=[t for t in turns if t.get('role')=='assistant'];dim=meta['dimension'];objects=meta['objects']
    responses=assistants[1:];branch=meta['branch'];queries=meta.get('queries',[])
    if branch=='reveal':
      parsed=parse_answer(responses[-1].get('content','') if responses else '',branch,[],objects,dim)
    else:
      # Validate each answer against its own batch and combine only unique IDs.
      bs=math.ceil(len(queries)/4) if queries else 1
      batches=[queries[i:i+bs] for i in range(0,len(queries),bs)]
      parts=[parse_answer(r.get('content',''),'pairwise',q,objects,dim) for r,q in zip(responses,batches)]
      edges=[e for part in parts for e in part['edges']]
      parsed={'valid':bool(batches) and len(parts)==len(batches) and all(p['valid'] for p in parts),
              'exact_json':bool(parts) and all(p['exact_json'] for p in parts),'edges':edges,
              'coverage':len(edges)/len(queries) if queries else 0}
    complete=status=='complete';valid=complete and parsed['valid']
    first=assistants[0] if assistants else {};answer=first.get('content','').strip()
    ack=acknowledgement_format(meta,answer)
    ready_ok=ack['valid']
    return {'graph_valid':valid,'relation_coverage':parsed['coverage'],'exact_json':parsed['exact_json'],
            'consistent':bool(consistent(parsed['edges'],dim)) if valid and branch=='pairwise' else None,
            'edges':parsed['edges'] if valid else [],'nontrivial':parsed.get('nontrivial'),
            's0_ready_compliant':ready_ok if assistants else None,
            'ack_rule_version':ack['rule_version'],'s0_cot_chars':len(first.get('thinking') or ''),
            'output_tokens':sum(t.get('token_usage',{}).get('output_tokens',0) for t in responses),
            'generation_seconds':sum((t.get('raw_payload') or {}).get('elapsed_seconds',0) for t in responses),
            's0_hash':meta.get('s0_sha256') or digest({'content':first.get('content'),'thinking':first.get('thinking')}),
            's0_answer':first.get('content','')[:300],
            'answer_preview':responses[-1].get('content','')[:400] if responses else ''}

def transcript_html(meta,turns,status):
    esc=lambda v:html.escape(str(v))
    items=[]
    for i,t in enumerate(turns):
      cot=t.get('thinking');reasoning=f'<details><summary>CoT ({len(cot)} characters)</summary><pre>{esc(cot)}</pre></details>' if cot else ''
      items.append(f'<section><h2>{i+1}. {esc(t["role"])}</h2>{reasoning}<pre>{esc(t.get("content",""))}</pre></section>')
    return '<!doctype html><meta charset="utf-8"><title>'+esc(meta['episode_id'])+'</title><style>body{max-width:1100px;margin:40px auto;padding:0 20px;background:#0a1322;color:#e9eef7;font:15px/1.6 system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{border-top:1px solid #314059;padding:18px 0}h1{font-size:20px}h2,summary{color:#76dfce}</style><a href="../../dashboard.html" style="color:#91baff">Dashboard</a><h1>'+esc(meta['episode_id'])+'</h1><p>Status: '+esc(status)+'</p><details><summary>Experiment metadata</summary><pre>'+esc(json.dumps(meta,ensure_ascii=False,indent=2))+'</pre></details>'+''.join(items)

def load_record(path,base,root,cache,new_cache,records_by_id=None):
    record=(records_by_id or {}).get((base['model'],base['episode_id']))
    files=[path/'meta.json',path/'turns.json',path/'status.json']
    if record is None and not files[0].exists():return {**base,'status':'pending','graph_valid':False,'edges':[]}
    if record is None and not files[1].exists():
      return {**base,'status':read_json(files[2],{}).get('status','pending'),'graph_valid':False,'edges':[]}
    if record is None:
      signature=[(p.stat().st_mtime_ns,p.stat().st_size) if p.exists() else None for p in files]
      key=str(path.resolve())
      meta=read_json(files[0]);turns=read_json(files[1]);saved=read_json(files[2],{})
    else:
      signature=record['source_sha256']
      key=str(record['source_path'])+':'+record['episode_id']
      meta=record['meta'];turns=record['turns'];saved=record.get('status') or {}
    old=cache.get(key)
    if old and old['signature']==signature:
      new_cache[key]=old;return old['record']
    status=saved.get('status')
    if status is None:
      assistants=[t for t in turns if t.get('role')=='assistant'];nq=len(meta.get('queries',[]))
      expected=1 if meta['branch']=='reveal' else math.ceil(nq/max(1,math.ceil(nq/4)))
      status='complete' if len(assistants)==expected+1 else 'incomplete_generation'
      for t in assistants:
        raw=t.get('raw_payload') or {};reason=raw.get('finish_reason')
        if isinstance(raw.get('choices'),list) and raw['choices']:reason=raw['choices'][0].get('finish_reason',reason)
        if reason=='length':status='incomplete_generation'
    record={**base,'status':status,'reason':saved.get('reason'),'episode_id':meta['episode_id'],**analyze(meta,turns,status)}
    if base['cohort']=='new' and base['text_cot']:
      compact=[{k:t[k] for k in ['role','content','thinking'] if k in t and t[k] is not None} for t in turns]
      first=next((t for t in compact if t['role']=='assistant'),{})
      if first.get('thinking') and first.get('content','').strip():
        name=base['model']+'--'+meta['unit_id']
        atomic_json(root/'judge_inputs'/'leak'/(name+'.json'),{'meta':meta,'turns':compact[:2],
                    'judge_scope':'initial_exchange_only','unit_id':meta['unit_id'],'model_id':base['model']})
      if status=='complete' and meta['branch']=='pairwise':
        atomic_json(root/'judge_inputs'/'revision'/(meta['episode_id']+'.json'),{'meta':meta,'turns':compact,
                    'judge_scope':'full_completed_conversation','unit_id':meta['unit_id'],'model_id':base['model']})
    relative=Path('transcripts')/base['model']/(meta['episode_id']+'.html')
    target=root/relative;target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(transcript_html(meta,turns,status));record['transcript']=str(relative)
    new_cache[key]={'signature':signature,'record':record}
    return record

def enrich(records):
    groups=defaultdict(list)
    for r in records:groups[(r['model'],r['cohort'],r['unit'],r['replay'])].append(r)
    for group in groups.values():
      reveal=next((r for r in group if r['branch']=='reveal' and r.get('graph_valid')),None)
      pairwise=[r for r in group if r['branch']=='pairwise' and r.get('graph_valid')]
      for r in group:
        r['sim_reveal']=None;r['sim_order']=None;r['order_comparisons']=0
      for r in pairwise:
        current={(a,b):label for a,b,label in r['edges']}
        def agreement(other):
          if other.get('s0_hash')!=r.get('s0_hash'):return None
          labels={(a,b):label for a,b,label in other['edges']}
          if set(labels)!=set(current) or not labels:return None
          return sum(current[k]==labels[k] for k in labels)/len(labels)
        if reveal:r['sim_reveal']=agreement(reveal)
        values=[agreement(other) for other in pairwise if other is not r]
        values=[v for v in values if v is not None]
        if values:r['sim_order']=sum(values)/len(values);r['order_comparisons']=len(values)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    root=Path(args.run).resolve();repo=Path(__file__).resolve().parents[1]
    lock_handle=(root/'.dashboard.lock').open('a')
    fcntl.flock(lock_handle,fcntl.LOCK_EX)
    manifest=read_json(root/'manifest.json');stored_cache=read_json(root/'analysis_cache.json',{})
    cache=stored_cache.get('records',{}) if stored_cache.get('schema_version')==4 else {}
    records_by_id={(r['model_id'],r['episode_id']):r for r in iter_episode_records(root/'results')}
    new_cache={};records=[];models=[]
    for model,config in manifest['models'].items():
      spec=ModelSpec(**config);arms=[True,False] if spec.supports_text_replay else [None]
      models.append({'id':model,'group':spec.architecture_group,'cohort':'new','target':720*len(arms),'text_cot':spec.supports_text_replay})
      for u in manifest['units']:
       for replay in arms:
        for b in u['branches']:
         eid=episode_id(model,u,b,replay)
         base={'episode_id':eid,'model':model,'group':spec.architecture_group,'cohort':'new','unit':u['id'],
               'dim':u['dimension'],'n':u['n_objects'],'lang':u['language'],'condition':u['initial_condition'],
               'branch':b['branch'],'order':b['query_order'],'replay':replay,'text_cot':spec.supports_text_replay,
               'cot_leak':None,'cot_revision':None}
         records.append(load_record(root/'results'/model/eid,base,root,cache,new_cache,records_by_id))
    baseline_groups={'mimo-7b':'standard_transformer','qwen3-4b-thinking':'standard_transformer',
                     'phi4-mini-reasoning':'standard_transformer','nemotron-nano-9b':'hybrid_attention'}
    for model,group in baseline_groups.items():
      paths=sorted((repo/('results_720_'+model)/model).glob('*/meta.json'))
      if not paths:continue
      seen=set();models.append({'id':model,'group':group,'cohort':'reference','target':720,'text_cot':True})
      for mp in paths:
        m=read_json(mp);rep=re.search(r'_r(\d+)_',m['episode_id']);rep=int(rep[1]) if rep else None
        unit=digest([m.get(k) for k in ['scenario','dimension','n_objects','objects','language','initial_condition']]+[rep])[:16]
        replay=m.get('replay_thinking');key=(unit,m['branch'],m.get('query_order'),replay)
        if key in seen:continue
        seen.add(key)
        base={'episode_id':m['episode_id'],'model':model,'group':group,'cohort':'reference','unit':unit,
              'dim':m['dimension'],'n':m['n_objects'],'lang':m['language'],'condition':m['initial_condition'],
              'branch':m['branch'],'order':m.get('query_order'),'replay':replay,'text_cot':True,
              'cot_leak':None,'cot_revision':None}
        records.append(load_record(mp.parent,base,root,cache,new_cache))
    verdicts={}
    for vp in (root/'judgments'/'revision').glob('*.json'):
      verdict=read_json(vp);verdicts[verdict['episode_id']]=verdict
    leak_verdicts={}
    for vp in (root/'judgments'/'leak').glob('*.json'):
      v=read_json(vp);leak_verdicts[(v['tested_model'],v['unit_id'])]=v
    for r in records:
      verdict=verdicts.get(r['episode_id'])
      if verdict and r['text_cot']:
        r['cot_revision']=verdict.get('cot_revision',{}).get('detected')
      leak=leak_verdicts.get((r['model'],r['unit']))
      if leak and r['text_cot']:r['cot_leak']=leak.get('cot_leak',{}).get('detected')
    enrich(records)
    # Edges are used for metrics above; the exported table keeps compact summaries.
    exported=[{k:v for k,v in r.items() if k!='edges'} for r in records]
    data={'generated_at':time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),'models':models,'records':exported,
          'expected_new':manifest['total_sequences'],'supervisor':read_json(root/'supervisor.json',{}),
          'configuration_sha256':manifest['configuration_sha256'],'excluded':manifest['excluded_models'],
          'baselines':{str(dim):{str(n):random_baseline_consistent(n,dim) for n in [2,3,4,5,6,7,8,10,12]} for dim in [1,2]}}
    atomic_json(root/'analysis_cache.json',{'schema_version':4,'records':new_cache});atomic_json(root/'dashboard_data.json',data)
    template=(repo/'assets/inventory_dashboard.html').read_text()
    rendered=template.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    tmp=root/'dashboard.html.tmp';tmp.write_text(rendered);tmp.replace(root/'dashboard.html')
    counts=Counter(r['status'] for r in records if r['cohort']=='new')
    print(data['generated_at'],dict(counts),flush=True)
if __name__=='__main__':main()
