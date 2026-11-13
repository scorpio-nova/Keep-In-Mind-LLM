"""Offline inventory and typed horizontal-relation scores, frozen before full run.

No arbitrary identity matching for duplicate color/shape types. Directed pair
multisets compare counts between object types; same-type pairs carry no identity
information and are excluded, with their coverage explicitly reported.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import argparse


def metric(predicted, expected):
    overlap=sum((predicted & expected).values())
    np,ng=sum(predicted.values()),sum(expected.values())
    return {"precision":overlap/np if np else 0.0,"recall":overlap/ng if ng else 0.0,
        "f1":2*overlap/(np+ng) if np+ng else None,"predicted":np,"expected":ng,"matched":overlap}


def pairs(sequence):
    return Counter((a,b) for i,a in enumerate(sequence) for b in sequence[i+1:] if a!=b)


def lcs(a,b):
    row=[0]*(len(b)+1)
    for x in a:
        previous=row;row=[0]
        for j,y in enumerate(b):row.append(previous[j]+1 if x==y else max(previous[j+1],row[-1]))
    return row[-1]


def parse(answer):
    text=answer.strip()
    if text.startswith('```') and text.endswith('```'):
        lines=text.splitlines();text='\n'.join(lines[1:-1])
    try:objects=json.loads(text)
    except (ValueError,TypeError):return None
    if not isinstance(objects,list) or not all(isinstance(o,dict) and isinstance(o.get('color'),str) and isinstance(o.get('shape'),str) for o in objects):return None
    return [(o['color'].strip().lower(),o['shape'].strip().lower()) for o in objects]


def score(answer, expected):
    parsed=parse(answer);pred=parsed if parsed is not None else []
    inventory=metric(Counter(pred),Counter(expected))
    relation=metric(pairs(pred),pairs(expected))
    # Invalid generated output is an actual failure, not a missing request.
    if parsed is None:
        inventory.update(precision=0.0,recall=0.0,f1=0.0)
        relation.update(precision=0.0,recall=0.0,f1=0.0 if pairs(expected) else None)
    matched_order=lcs(pred,expected)
    return {"valid_output":parsed is not None,"exact_ordered_scene":parsed==expected,
        "object_f1":inventory['f1'],"horizontal_type_pair_f1":relation['f1'],
        "lcs_recall":matched_order/len(expected),"predicted_objects":len(pred) if parsed is not None else None,
        "expected_objects":len(expected),"object_counts":inventory,"relation_counts":relation,
        "gt_type_distinguishable_pair_fraction":sum(pairs(expected).values())/(len(expected)*(len(expected)-1)/2),
        "scope":"Screen-horizontal type-pair multiset metric. No 3D/front-back claims; duplicate identities unresolved."}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args()
    root=args.root;data=root/'data'
    manifest=json.loads((data/'manifest.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text())
    case_by_id={c['case_id']:c for c in manifest['cases']}
    rows=[];missing=[];errors=[]
    for kind,arms in [(k,protocol['base_arms'] if k!='cvrr8' else protocol['cvrr_arms']) for k in ['base8','base32','cvrr8']]:
        for c in manifest['cases']:
            gt=json.loads((data/c['ground_truth']).read_text())
            expected=[(o['color'],o['shape']) for o in sorted(gt['objects'],key=lambda o:o['pixel_coords'][0])]
            for arm in arms:
                p=root/'results'/kind/f"{c['case_id']}_{arm}.json"
                if not p.exists():missing.append({'kind':kind,'case_id':c['case_id'],'n_objects':c['n_objects'],'arm':arm});continue
                r=json.loads(p.read_text())
                assert r['status']=='generated'
                row={'kind':kind,'case_id':c['case_id'],'n_objects':c['n_objects'],'arm':arm,
                    'hit_token_budget':r['hit_token_budget'],'generated_tokens':r['generated_tokens'],**score(r['answer'],expected)}
                rows.append(row)
        for p in (root/'results'/kind).glob('*_error.json'):errors.append(json.loads(p.read_text()))
    groups=defaultdict(list)
    for row in rows:
        groups[(row['kind'],row['arm'],row['n_objects'])].append(row)
        groups[(row['kind'],row['arm'],'all')].append(row)
    summaries=[]
    for (kind,arm,n),group in sorted(groups.items(),key=lambda x:str(x[0])):
        summary={'kind':kind,'arm':arm,'n_objects':n,'generated_scenes':len(group),'planned_scenes':40 if n=='all' else 5,
            'valid_scenes':sum(r['valid_output'] for r in group),'truncated_scenes':sum(r['hit_token_budget'] for r in group)}
        for key in ['object_f1','horizontal_type_pair_f1','lcs_recall','exact_ordered_scene']:
            values=[float(r[key]) for r in group if r[key] is not None]
            summary[key]=sum(values)/len(values) if values else None
        summaries.append(summary)
    report={'protocol':{'version':'typed_horizontal_v1','invalid_generated_outputs_score_zero':True,
        'missing_execution_outputs_not_scored':True,'aggregation':'Scene macro mean, paired frozen images. Per-N only five scenes, descriptive.',
        'identity':'color+shape types; duplicate same-type pairs excluded, multiset edge counts avoid arbitrary assignment',
        'scope':'Not official IR3D 3D score. No front/back or Blender/coordinate score.'},
        'generated':len(rows),'expected':protocol['expected_generated_answers'],'missing':missing,
        'execution_errors':errors,'summaries':summaries,'rows':rows}
    target=root/'scoring';target.mkdir(exist_ok=True)
    tmp=target/'scores.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2));tmp.replace(target/'scores.json')
    for name,values in [('by_n.csv',summaries),('per_case.csv',rows),('missing.csv',missing)]:
        scalar=[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in values]
        fields=list(scalar[0]) if scalar else ['kind','case_id','n_objects','arm']
        with (target/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(scalar)
    print(json.dumps({'generated':len(rows),'expected':protocol['expected_generated_answers'],'errors':len(errors)}),flush=True)


if __name__=='__main__':main()
