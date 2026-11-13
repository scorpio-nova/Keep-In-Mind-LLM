"""Dashboard scoring functions, reused for API reference alignment.
JSON extraction follows the current shared decoder; the original base is recorded below.
Source: profile_output/ouro_acceleration_20260910/remote_evidence_20260911/build_inventory_dashboard.py
Source SHA256: 75f6ee840a7122c3ab4029bb482194e02fdaad73daf9dabb665f3dc83b4e6ac7
Only pure scoring/rendering functions are copied; no experiment execution or judge calls.
"""
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
from src.analysis import consistent, reveal_to_edges

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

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
    from src.sample_tags import acknowledgement_format
    ready_ok=acknowledgement_format(meta,answer)['valid']
    return {'graph_valid':valid,'relation_coverage':parsed['coverage'],'exact_json':parsed['exact_json'],
            'consistent':bool(consistent(parsed['edges'],dim)) if valid and branch=='pairwise' else None,
            'edges':parsed['edges'] if valid else [],'nontrivial':parsed.get('nontrivial'),
            's0_ready_compliant':ready_ok if assistants else None,'s0_cot_chars':len(first.get('thinking') or ''),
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
