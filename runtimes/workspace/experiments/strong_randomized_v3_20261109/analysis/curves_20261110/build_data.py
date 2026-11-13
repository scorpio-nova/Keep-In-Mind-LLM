"""Freeze per-N curve points from final judged rows, without API calls."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
SNAP=RUN/'analysis/judged_reports/20261110_094332'
sys.path.insert(0,str(RUN/'frozen'))
from experiments.anti_shortcut_20261107.protocol import agreement

MODELS=['nanbeige33','llama70','qwen122']
REGIMES=['greedy','model_default']
SCREENS=['all','clean','strict']

def main():
    data=json.loads((SNAP/'DATA.json').read_text())
    provenance=json.loads((SNAP/'PROVENANCE.json').read_text())['files']
    sources={}
    for rel,h in provenance.items():
        p=RUN/rel
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,rel
        if '/sources/' in rel:
            s=json.loads(p.read_text());sources[s['identity']]=s
    assert len(data['rows'])==600 and data['fully_assessed']==582
    points=[];pair_checks=0
    for regime in REGIMES:
        for screen in SCREENS:
            for model in MODELS:
                for dim in [1,2]:
                    for n in range(3,13):
                        group=[r for r in data['rows'] if (r['regime'],r['model'],r['dim'],r['n'])==(regime,model,dim,n)]
                        assert len(group)==5 and len({r['s0_sha256'] for r in group})==1
                        assessed=[r for r in group if r['fully_assessed']]
                        selected=[r for r in assessed if screen=='all' or (r['clean'] is True if screen=='clean' else r['privacy_strict'] is True)]
                        valid=[r for r in selected if r['strict_metrics']['valid']]
                        pair_values=[agreement(a['strict_metrics']['edges'],b['strict_metrics']['edges'],sources[a['identity']]['meta']['objects'],dim) for a,b in combinations(valid,2)]
                        pair_checks+=len(pair_values)
                        raw=sum(r['strict_metrics']['consistent'] is True for r in valid)
                        effective=sum(r['strict_metrics']['success'] is True for r in valid)
                        points.append(dict(regime=regime,screen=screen,model=model,dim=dim,n=n,planned=5,
                            complete=sum(r['generation_status']=='complete' for r in group),fully_assessed=len(assessed),
                            judge_unknown=sum(r['generation_status']=='complete' and not r['fully_assessed'] for r in group),
                            selected=len(selected),valid=len(valid),C_raw_count=raw,C_effective_count=effective,
                            C_raw=raw/len(valid) if valid else None,C_effective=effective/len(valid) if valid else None,
                            A=sum(pair_values)/len(pair_values) if pair_values else None,A_pairs=len(pair_values),
                            valid_per_planned=len(valid)/5,effective_per_planned=effective/5))
    # Cross-check all-screen numerators/A against the immutable final summaries.
    for p in [x for x in points if x['screen']=='all']:
        s=next(x for x in data['strata'] if (x['model'],x['regime'],x['dim'],x['n'])==(p['model'],p['regime'],p['dim'],p['n']))
        g=s['judged_graph']
        assert (p['valid'],p['C_raw_count'],p['C_effective_count'],p['A_pairs'])==(g['valid'],g['C_raw_count'],g['C_effective_count'],g['A_pairs'])
        assert p['A']==g['A'] if p['A'] is None else abs(p['A']-g['A'])<1e-12
    payload=dict(source_snapshot=str(SNAP),input_DATA_sha256=hashlib.sha256((SNAP/'DATA.json').read_bytes()).hexdigest(),
        models=MODELS,regimes=REGIMES,screens=SCREENS,n_values=list(range(3,13)),points=points,
        definitions=dict(all='All fully judged complete trajectories; no privacy filtering; excludes 7 unknown judges',
          clean='First-turn leak false AND revision false; following-turn leakage is permitted',
          strict='First-turn leak false AND following-turn leak false AND revision false',
          C_raw='Consistent strict-format graphs / selected strict-format-valid graphs',
          C_effective='Consistent and nontrivial strict-format graphs / selected strict-format-valid graphs',
          A='Frozen orientation-normalized agreement across distinct branches sharing this one S0',
          support='5 planned branches; at most 10 comparable branch pairs per N/dimension/model/regime',
          uncertainty='Descriptive only; no independent-branch CI, interpolation or model ranking'),
        audit=dict(source_verdict_hashes_verified=len(provenance),frozen_agreement_pair_calculations=pair_checks,
                   all_screen_matches_final_snapshot=True,unknown_not_privacy_pass=True))
    (HERE/'plot_data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    with (HERE/'points.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
    print(json.dumps(payload['audit']))

if __name__=='__main__':main()
