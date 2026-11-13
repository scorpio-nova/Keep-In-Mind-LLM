"""Per-model curves: ALL is independent of judge completeness/privacy labels."""
from pathlib import Path
from itertools import combinations
import csv
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
SNAP=RUN/'analysis/judged_reports/20261110_094332'
sys.path.insert(0,str(RUN/'frozen'))
from experiments.anti_shortcut_20261107.protocol import agreement,score

MODELS=['nanbeige33','llama70','qwen122']
REGIMES=['greedy','model_default']
SCREENS=['all','strict','clean']

def main():
    data=json.loads((SNAP/'DATA.json').read_text())
    provenance=json.loads((SNAP/'PROVENANCE.json').read_text())['files']
    sources={}
    for rel,h in provenance.items():
        path=RUN/rel
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h,rel
        if '/sources/' in rel:
            s=json.loads(path.read_text());sources[s['identity']]=s
    graph_checks=0
    for r in data['rows']:
        assert r['strict_metrics']==sources[r['identity']]['strict_metrics']
        if r['strict_metrics']['valid']:
            actual=score(r['strict_metrics']['edges'],sources[r['identity']]['meta']['objects'],r['dim'])
            for k in ['valid','consistent','nontrivial','success']:assert actual[k]==r['strict_metrics'][k]
            graph_checks+=1
    points=[];pairs_checked=0
    for regime in REGIMES:
        for screen in SCREENS:
            for model in MODELS:
                for dim in [1,2]:
                    for n in range(3,13):
                        group=[r for r in data['rows'] if (r['regime'],r['model'],r['dim'],r['n'])==(regime,model,dim,n)]
                        assert len(group)==5 and len({r['s0_sha256'] for r in group})==1
                        complete=[r for r in group if r['generation_status']=='complete']
                        # ALL path never consults judge completeness or semantic labels.
                        selected=complete if screen=='all' else [r for r in complete if r['fully_assessed'] and
                            (r['privacy_strict'] is True if screen=='strict' else r['clean'] is True)]
                        valid=[r for r in selected if r['strict_metrics']['valid']]
                        values=[agreement(a['strict_metrics']['edges'],b['strict_metrics']['edges'],sources[a['identity']]['meta']['objects'],dim) for a,b in combinations(valid,2)]
                        pairs_checked+=len(values)
                        raw=sum(r['strict_metrics']['consistent'] is True for r in valid)
                        effective=sum(r['strict_metrics']['success'] is True for r in valid)
                        points.append(dict(model=model,regime=regime,screen=screen,dim=dim,n=n,
                            planned=5,complete=len(complete),fully_judged=sum(r['fully_assessed'] for r in group),
                            judge_unknown=sum(not r['fully_assessed'] for r in complete),retained=len(selected),valid=len(valid),
                            valid_total=5,C_raw_count=raw,C_effective_count=effective,
                            C_raw=raw/len(valid) if valid else None,C_effective=effective/len(valid) if valid else None,
                            A=sum(values)/len(values) if values else None,A_pairs=len(values),A_pairs_total=10,
                            uses_privacy_screen=screen!='all'))
    previous=json.loads((RUN/'analysis/curves_20261110/plot_data.json').read_text())
    old={(r['model'],r['regime'],r['screen'],r['dim'],r['n']):r for r in previous['points']}
    changed=[];filtered_checked=0
    for r in points:
        k=tuple(r[x] for x in ['model','regime','screen','dim','n']);p=old[k]
        if r['screen']!='all':
            for field in ['valid','C_raw_count','C_effective_count','A','A_pairs']:assert r[field]==p[field]
            filtered_checked+=1
        elif any(r[f]!=p[f] for f in ['valid','C_raw_count','A','A_pairs']):
            changed.append(dict(model=r['model'],regime=r['regime'],dim=r['dim'],n=r['n'],
                                previous_judged_only_valid=p['valid'],all_generated_valid=r['valid']))
    prior=json.loads((RUN/'analysis/interpretation_20261110/ANALYSIS.json').read_text())
    for summary in prior['all_generation']:
        selected=[r for r in points if (r['model'],r['regime'],r['screen'])==(summary['model'],summary['regime'],'all')]
        assert sum(r['valid'] for r in selected)==summary['strict_valid']
        assert sum(r['C_effective_count'] for r in selected)==summary['strict_C_effective']
    payload=dict(source_snapshot=str(SNAP),source_DATA_sha256=hashlib.sha256((SNAP/'DATA.json').read_bytes()).hexdigest(),
        models=MODELS,regimes=REGIMES,screens=SCREENS,n_values=list(range(3,13)),points=points,
        definitions=dict(all='All complete strict-format-valid generation, regardless of judge availability or privacy labels',
            strict='First-turn leak, following-turn leak and revision all explicitly false; both A endpoints pass',
            clean='First-turn leak and revision explicitly false; following-turn leakage permitted; both A endpoints pass',
            C_raw='Consistent complete strict-format graph count / retained valid graph count',
            A='Mean frozen canonical relation agreement across valid retained branches sharing the same S0',
            total='Original planned 5 trajectories and 10 branch pairs; never reduced after failures or filtering',
            baseline='Unconditional independent uniform-label reference: C=(N!/2**choose(N,2))**dim; A=2**(-dim); not a privacy-conditioned null'),
        audit=dict(source_verdict_hashes_verified=len(provenance),strict_graph_scores_recomputed=graph_checks,
            frozen_agreement_pair_calculations=pairs_checked,filtered_cells_equal_previous=filtered_checked,
            all_coverage_matches_independent_generation_analysis=True,all_changed_from_previous_judged_only=changed,
            missing_not_zero=True,no_API_calls=True))
    (HERE/'RESULTS.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    with (HERE/'points.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
    print(json.dumps(payload['audit'],ensure_ascii=False))

if __name__=='__main__':main()
