"""Align old11 + new3 under common V3 recoverable graph scoring; descriptive SD."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import csv
import hashlib
import json
import statistics
import sys

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
ROOT=HERE.parents[3]
OLD=ROOT/'rebuttal/random_pairwise_v3_20261108'
SNAP=RUN/'analysis/judged_reports/20261110_094332'
sys.path.insert(0,str(RUN/'frozen'))
from experiments.anti_shortcut_20261107.protocol import normalize,score

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvout(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pair_score(a,b):
    left={tuple(k):v for k,v in a['canonical']};right={tuple(k):v for k,v in b['canonical']}
    assert left.keys()==right.keys() and left
    return sum(left[k]==right[k] for k in left)/len(left)
def same(a,b):return a==b if a is None or b is None else abs(a-b)<1e-12

def main():
    old=json.loads((HERE/'OLD_SOURCE_RECORDS.json').read_text())
    prior=json.loads((OLD/'reports/mimo_paper_curves_20261109_v1/RESULTS.json').read_text())
    reference=OLD/'reports/uncertainty_review_20261110_v1/POINTS_WITH_UNCERTAINTY.csv'
    ref=list(csv.DictReader(reference.open()))
    old_manifest=json.loads((OLD/'greedy_stage/source_gpu/manifest.json').read_text())
    manifest=json.loads((RUN/'manifest.json').read_text())
    judge=json.loads((RUN/'evaluation/mimo_v26pro_v381/manifest.json').read_text())
    assert manifest['units']==old_manifest['units']
    assert manifest['s0_policy']==old_manifest['s0_policy']
    for k in ['prompt_sha256','judge_model','temperature','max_tokens']:
        oldkey='model' if k=='judge_model' else k
        assert judge[k]==old_manifest['judge'][oldkey]
    hashes={}
    for rel,h in old['provenance']['input_hashes'].items():
        assert sha(ROOT/rel)==h;hashes[rel]=h
    for rel,h in old['provenance']['verdict_hashes'].items():
        assert sha(ROOT/rel)==h;hashes[rel]=h
    data=json.loads((SNAP/'DATA.json').read_text())
    new_sources={}
    for rel,h in json.loads((SNAP/'PROVENANCE.json').read_text())['files'].items():
        assert sha(RUN/rel)==h
        hashes[str((RUN/rel).relative_to(ROOT))]=h
        if '/sources/' in rel:
            x=json.loads((RUN/rel).read_text());new_sources[x['identity']]=x
    rows=[dict(r,cohort='old11') for r in old['rows']]
    strict_differences=[]
    for r in data['rows']:
        src=new_sources[r['identity']];metrics=r['metrics']
        assert metrics==src['metrics']
        valid=r['generation_status']=='complete' and metrics['valid']
        if valid:
            outcome=score(metrics['edges'],src['meta']['objects'],r['dim'])
            assert outcome['consistent']==metrics['consistent']
        if metrics['valid']!=r['strict_metrics']['valid']:
            strict_differences.append(dict(identity=r['identity'],model=r['model'],regime=r['regime'],legacy_valid=metrics['valid'],strict_valid=r['strict_metrics']['valid']))
        canonical=normalize(metrics['edges'],src['meta']['objects'],r['dim']) if valid else None
        rows.append(dict(episode_id=r['identity'],model=r['model'],regime=r['regime'],unit=r['unit'],n=r['n'],dim=r['dim'],
            order=r['branch'],replay=manifest['models'][r['model']]['thinking'],s0_sha256=r['s0_sha256'],
            status=r['generation_status'],source_sha256=r['source_file_sha256'],graph_valid=bool(valid),
            consistent=metrics['consistent'] if valid else None,clean=r['clean'],strict=r['privacy_strict'],
            canonical=[[list(k),v] for k,v in canonical.items()] if canonical is not None else None,cohort='new3'))
    assert len(rows)==2800
    models=prior['models']+['nanbeige33','llama70','qwen122']
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['regime'],r['dim'],r['n']].append(r)
    points=[];branches=[];pairrows=[]
    for model in models:
        for regime in ['greedy','model_default']:
            for screen in ['all','strict','clean']:
                for dim in [1,2]:
                    for n in range(3,13):
                        group=groups[model,regime,dim,n]
                        assert len(group)==5 and len({r['s0_sha256'] for r in group})==1
                        valid=[r for r in group if r['graph_valid'] and (screen=='all' or r[screen] is True)]
                        cs=[int(r['consistent']) for r in valid];aps=[]
                        for a,b in combinations(valid,2):
                            assert a['order']!=b['order'] and a['s0_sha256']==b['s0_sha256']
                            v=pair_score(a,b);aps.append(v)
                            pairrows.append(dict(model=model,regime=regime,screen=screen,dim=dim,N=n,left=a['episode_id'],right=b['episode_id'],score=v,s0_sha256=a['s0_sha256']))
                        for r in valid:
                            branches.append(dict(model=model,regime=regime,screen=screen,dim=dim,N=n,episode_id=r['episode_id'],C_raw=int(r['consistent']),s0_sha256=r['s0_sha256']))
                        for metric,values in [('C_raw',cs),('A',aps)]:
                            points.append(dict(model=model,cohort=group[0]['cohort'],regime=regime,screen=screen,dim=dim,N=n,metric=metric,
                                value=statistics.mean(values) if values else None,sample_sd=statistics.stdev(values) if len(values)>=2 else None,
                                observed_score_count=len(values),n_retained=len(valid),m_planned=5,pairs_retained=len(aps),pairs_planned=10,
                                independent_S0_planned=1,sd_scope='trajectory outcomes' if metric=='C_raw' else 'dependent pair scores, not SE',
                                parser='Original V3 recoverable JSON graph; strict format reported separately'))
    lookup={(p['model'],p['regime'],p['screen'],p['dim'],p['N'],p['metric']):p for p in points}
    for p in prior['metrics']:
        for metric in ['C_raw','A']:
            q=lookup[p['model'],p['regime'],p['screen'],p['dim'],p['n'],metric]
            assert same(p[metric],q['value'])
            assert (p['valid'],p['order_comparisons'])==(q['n_retained'],q['pairs_retained'])
    for p in ref:
        q=lookup[p['model'],p['regime'],p['screen'],int(p['dim']),int(p['N']),p['metric']]
        assert same(float(p['value']) if p['value'] else None,q['value'])
        assert same(float(p['sample_sd']) if p['sample_sd'] else None,q['sample_sd'])
    styles={
        'qwen3-4b-instruct':('Qwen3-4B-I','#527F3A','o'),'qwen3-4b-thinking':('Qwen3-4B-T','#1f66b4','o'),
        'qwen3.8-27b':('Qwen3.8-27B','#00858c','o'),'mimo-7b':('MiMo-7B','#408cad','o'),
        'nemotron-nano-9b':('Nemotron-9B','#275780','o'),'phi4-mini-reasoning':('Phi4-mini','#328e76','o'),
        'huginn-3.5b':('Huginn-3.5B','#c44920','^'),'ouro-1.4b':('Ouro-1.4B','#b58025','^'),
        'ouro-2.6b':('Ouro-2.6B','#bb3658','^'),'ouro-1.4b-thinking':('Ouro-1.4B-T','#aa561e','^'),
        'ouro-2.6b-thinking':('Ouro-2.6B-T','#aa3157','^'),'nanbeige33':('Nanbeige4.3-33B [new]','#0072B2','o'),
        'llama70':('Llama3.3-70B [new]','#D55E00','o'),'qwen122':('Qwen3.5-122B-A10B [new]','#009E73','o')}
    # Use exact colors/markers of the reference export for the original 11 models.
    sys.path.insert(0,str(ROOT/'paper/overleaf/tools/external_eval'))
    import plots
    for m in plots.MODELS:
        key=m[0].replace('_completion_20260912','')
        if key in prior['models'] and m[1]!='off':styles[key]=(plots.short_label(m).removesuffix(' on'),m[4],plots.MARKERS[m[3]])
    alignment=dict(unit_json_exact_match=True,s0_policy_exact_match=True,judge_prompt_and_parameters_exact_match=True,
        units=20,branches=5,n_values=list(range(3,13)),same_greedy_rule=True,
        parser='Original recoverable V3 for both cohorts; no reparsing to alter source text',
        strict_format_difference_rows=strict_differences,
        differences=['Different model-generated S0 across models/cohorts, one actual S0 per cell',
          'New native Transformers BF16 SDPA/layer sharding; old model-specific vLLM/native backends',
          'Different model context limits, templates and model-default sampling presets; default is a named policy category, not equal temperature',
          'Nan/Qwen and prior thinking models replay full visible thinking; Llama/instruct models show response only',
          'No causal scale/replay/privacy or overall ranking claim from aligned descriptive panels'],
        old_default=old_manifest['sampling_policies'],new_default={m:v['policies'] for m,v in manifest['models'].items()})
    audit=dict(status='passed',old_sealed_episodes_verified=2200,source_judge_files_verified=len(hashes),
        old_metric_points_unchanged=len(prior['metrics'])*2,reference_means_and_SD_unchanged=len(ref),
        combined_metric_points=len(points),raw_episodes=2800,missing_not_zero=True,SD_ddof=1,SD_not_CI=True,no_API_calls=True)
    payload=dict(models=models,styles=styles,regimes=['greedy','model_default'],screens=['all','strict','clean'],points=points,alignment=alignment,audit=audit,
        provenance={'old_compact':sha(HERE/'OLD_SOURCE_RECORDS.json'),'old_reference_sd_csv':sha(reference),'new_DATA':sha(SNAP/'DATA.json'),
          'old_manifest':sha(OLD/'greedy_stage/source_gpu/manifest.json'),'new_manifest':sha(RUN/'manifest.json')})
    (HERE/'RESULTS.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    (HERE/'ALIGNMENT.json').write_text(json.dumps(alignment,ensure_ascii=False,indent=2)+'\n')
    (HERE/'SOURCE_HASHES.json').write_text(json.dumps(hashes,indent=2)+'\n')
    csvout('POINTS_MEAN_SD.csv',points);csvout('RETAINED_BRANCH_SCORES.csv',branches);csvout('DEPENDENT_PAIR_SCORES.csv',pairrows)
    print(json.dumps(audit))

if __name__=='__main__':main()
