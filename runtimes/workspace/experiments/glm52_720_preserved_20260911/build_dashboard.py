#!/usr/bin/env python3
"""Publish the fixed GLM 720-slot design, retaining launch provenance per case."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.recurrent720_20260908.api_reference_20260911.scoring import analyze, enrich, transcript_html
from experiments.recurrent720_20260908.api_reference_20260911.build_reference import s0_identity
from src.sample_tags import acknowledgement_format
RUN=ROOT/'experiments/recurrent720_20260908'
SERIES='glm52_preserved_720'
def read(p):return json.loads(p.read_text())
def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def build():
    manifest=read(HERE/'manifest.json');units={u['id']:u for u in manifest['units']}
    progress=read(HERE/'progress.json') if (HERE/'progress.json').exists() else {}
    records=[]
    for slot in manifest['slots']:
        u=units[slot['unit']];path=ROOT/slot['path'];status=read(path/'status.json')['status'] if (path/'status.json').exists() else 'not_collected'
        if status=='running' and progress.get('status')!='running':status='not_collected'
        present=status!='not_collected';meta=read(path/'meta.json') if present else {};turns=read(path/'turns.json') if present else []
        s0=s0_identity(turns) if present else None
        branch='reveal' if slot['branch']=='reveal' else 'pairwise'
        r=dict(episode_id=slot['episode_id'],model='glm-5.2',cohort='api',group='api_reference',source_batch=SERIES,
            batch_label='GLM-5.2 · 720 条 · 保留式思考开启',api_batch='current',inference_stage='api',
            unit=SERIES+':'+u['id']+(':'+s0[:16] if s0 else ''),dim=u['dimension'],n=u['n_objects'],lang=u['language'],condition=u['initial_condition'],rep=u['rep'],
            branch=branch,order=None if branch=='reveal' else slot['branch'],replay=True,replay_label='Preserved thinking on',text_cot=True,status=status,
            temperature=0,seed=None,thinking_budget=8192,max_tokens=8192,reasoning_effort='max',thinking_clear_setting=False,provider='zhipu',
            source_path=slot['path'],source_archive=None,origin_batch=slot['origin'],origin_source_path=slot.get('source_path'),
            replay_evidence='Same historical/current client sends reasoning_content and thinking.clear_thinking=false. Historical HTTP request bodies not captured.',
            cot_leak=None,cot_revision=None,graph_valid=False,consistent=None,relation_coverage=0,generation_tags=[])
        if present:
            r.update(analyze(meta,turns,status));r['s0_hash']=s0
            if meta.get('retry_provenance'):
                r['retry_provenance']=meta['retry_provenance']
            first=next((t for t in turns if t['role']=='assistant'),{})
            r['s0_ready_compliant']=acknowledgement_format(meta,first.get('content'))['valid'] if first else None
            r['first_response_at']=first.get('timestamp');r['last_response_at']=max(t.get('timestamp',0) for t in turns)
            rel=Path('api_reference_20260911/transcripts')/SERIES/(r['episode_id']+'.html')
            dest=RUN/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(transcript_html(meta,turns,status).replace('../../dashboard.html','../../../dashboard.html'))
            r['transcript']=str(rel)
        records.append(r)
    enrich(records)
    records=[{k:v for k,v in r.items() if k!='edges'} for r in records]
    assert len(records)==720
    audit=dict(label='GLM-5.2 · 720 条 · 保留式思考开启',target=720,directories=sum(r['status']!='not_collected' for r in records),
        selected=sum(r['status']!='not_collected' for r in records),status_counts=dict(Counter(r['status'] for r in records)),
        imported=487,origin_counts=dict(Counter(r['origin_batch'] for r in records if r['status']!='not_collected')),
        policy=manifest['policy'],validation=manifest['validation'],settings=manifest['settings'],protocol_note=manifest['protocol_note'],run_state=progress.get('status','prepared'))
    if (HERE/'retry_report.json').exists():
        audit['retry_report']=read(HERE/'retry_report.json')
        audit['policy']+=' On explicit user request, each of the two length-limited branches gets one retry with the same S0 and settings; successful retries replace the main results, with original copies in the retry audit.'
    model=dict(id='glm-5.2',group='api_reference',cohort='api',source_batch=SERIES,target=720,text_cot=True)
    dump(HERE/'dashboard_data.json',dict(models=[model],records=records,audit={SERIES:audit}))
    base=read(RUN/'snapshots/completed_20260911/api_reference_20260911/data.json')
    removed={'glm52_current_1rep','glm52_current_2rep'}
    base['models']=[r for r in base['models'] if r['source_batch'] not in removed]+[model]
    base['records']=[r for r in base['records'] if r['source_batch'] not in removed]+records
    base['audit']={k:v for k,v in base['audit'].items() if k not in removed}|{SERIES:audit}
    base['imported_at']=time.time()
    dump(RUN/'api_reference_20260911/data.json',base)
    print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':build()
