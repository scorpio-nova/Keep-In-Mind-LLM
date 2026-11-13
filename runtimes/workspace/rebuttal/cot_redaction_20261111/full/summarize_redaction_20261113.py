"""Read-only recomputation from saved paired responses; no model/network calls."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json
from core import parse_answers, write

ROOT=Path(__file__).resolve().parent
KEYS=['paired_contexts','paired_relations','changed_relations','history_determined_relations','history_determined_changed','full_known_axes','full_known_axes_followed','clean_known_axes','clean_known_axes_followed']

def proposed(label,dim,a,b):
    out=[('x',a,b) if (label=='LEFT' if dim==1 else label.endswith('W')) else ('x',b,a)]
    if dim==2: out.append(('y',b,a) if label.startswith('N') else ('y',a,b))
    return out

def analyze(name,path):
    result=json.loads(path.read_text()); base=path.parent
    per=defaultdict(Counter); buckets=defaultdict(Counter); ids=set(); sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()}
    for row in result['rows']:
        if 'paired_relations' not in row: continue
        jid=row['id']; assert jid not in ids; ids.add(jid)
        jobpath=ROOT/'inputs'/f'{jid}.json';job=json.loads(jobpath.read_text()); dim=job['dimension']; facts={tuple(f) for f in job['closure']['facts']}
        arms={}
        for arm in ['full','clean']:
            p=base/'remote/eight_a800/continuations'/arm/f'{jid}.json'
            value=json.loads(p.read_text()); assert value['finish_reason']=='stop'
            assert value['fresh_kv'] and value['do_sample'] is False and value['seed']==2026
            arms[arm]={(a,b):v for a,b,v in parse_answers(value['text'],job['query_map'],dim,job['query_ids'])}
            sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
        assert arms['full'].keys()==arms['clean'].keys()
        edit=json.loads((base/'cleaned'/f'{jid}.json').read_text()); assert edit['status']=='passed'
        c=per[row['model']]; c['paired_contexts']+=1
        for (a,b),full in arms['full'].items():
            clean=arms['clean'][a,b]; changed=full!=clean
            fp=proposed(full,dim,a,b);cp=proposed(clean,dim,a,b)
            known=[any((axis,a,b) in facts or (axis,b,a) in facts for _ in [0]) for axis in ('x','y')[:dim]]
            nknown=sum(known); fully=nknown==dim
            bucket='fully_determined' if fully else 'partially_determined' if nknown else 'no_known_axis'
            c['paired_relations']+=1;c['changed_relations']+=changed
            c['history_determined_relations']+=fully;c['history_determined_changed']+=fully and changed
            bkt=buckets[bucket];bkt['relations']+=1;bkt['changed']+=changed
            known_changed=any(k and f!=g for k,f,g in zip(known,fp,cp))
            bkt['changed_known_axis']+=known_changed
            for arm,p in [('full',fp),('clean',cp)]:
                c[f'{arm}_known_axes']+=nknown
                c[f'{arm}_known_axes_followed']+=sum(k and f in facts for k,f in zip(known,p))
                if fully:c[f'{arm}_fully_determined_followed']+=all(f in facts for f in p)
        assert sum(arms['full'][k]!=arms['clean'][k] for k in arms['full'])==row['changed_relations']
    for summary in result['summaries']:
        for k in KEYS: assert per[summary['model']][k]==summary['counts'].get(k,0),(name,summary['model'],k)
    totals=Counter()
    for c in per.values():totals.update(c)
    return dict(name=name,source_results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),totals=dict(totals),models={m:dict(v) for m,v in per.items()},buckets={m:dict(v) for m,v in buckets.items()},paired_ids=sorted(ids),source_file_sha256=sources)

if __name__=='__main__':
    primary=analyze('MiMo separate editor/checker calls',ROOT/'RESULTS.json')
    supplement=analyze('Sol same-assistant self-review',ROOT/'sol_review_20261112/RESULTS.json')
    assert set(primary['paired_ids']).isdisjoint(supplement['paired_ids'])
    out=dict(scope='Saved fixed-original-history prefix pairs; descriptive label sensitivity, not online C/A or objective accuracy.',primary=primary,sol_supplement=supplement,no_generation_calls=True)
    write(ROOT/'SUMMARY_RECOMPUTED_20261113.json',out)
    for value in [primary,supplement]:
        print(value['name']); print(json.dumps(value['totals']));print(json.dumps(value['buckets']))
        for m,c in value['models'].items():
            print(m,c['paired_contexts'],f"{c['changed_relations']}/{c['paired_relations']}",f"{c['history_determined_changed']}/{c['history_determined_relations']}",f"{c['full_known_axes_followed']}/{c['full_known_axes']} -> {c['clean_known_axes_followed']}/{c['clean_known_axes']}")
