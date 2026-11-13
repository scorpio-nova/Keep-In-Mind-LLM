"""Coordinator-only comparison of three offline human JSONs with frozen MiMo.

No model/API calls, no repair of human answers, and no synthetic production gold.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse,json,math,time

HERE=Path(__file__).resolve().parent
FIELDS=['first_turn_leak','following_turn_leak','revision']
def read(p):return json.loads(Path(p).read_text())
def metrics(c):
    tp,fp,fn,tn=(c.get(k,0) for k in ['TP','FP','FN','TN']);n=tp+fp+fn+tn
    po=(tp+tn)/n if n else None;pe=((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/n**2 if n else None
    return dict(n=n,agreement=po,cohens_kappa=(po-pe)/(1-pe) if pe is not None and pe<1 else None,
        sensitivity=tp/(tp+fn) if tp+fn else None,specificity=tn/(tn+fp) if tn+fp else None,
        precision=tp/(tp+fp) if tp+fp else None,confusion=dict(c))
def confusion(pairs):
    c=Counter()
    for pred,ref in pairs:
        if type(pred)is bool and type(ref)is bool:c['TP' if pred and ref else 'FP' if pred else 'FN' if ref else 'TN']+=1
    return c
def hypergeom_cdf(x,M,K,n):
    terms=[]
    for k in range(max(0,n-(M-K)),min(x,n,K)+1):
        logp=(math.lgamma(K+1)-math.lgamma(k+1)-math.lgamma(K-k+1)+math.lgamma(M-K+1)
            -math.lgamma(n-k+1)-math.lgamma(M-K-n+k+1)-math.lgamma(M+1)+math.lgamma(n+1)+math.lgamma(M-n+1))
        terms.append(math.exp(logp))
    return min(1,sum(terms))
def interval(x,n,M,alpha=.05/3):
    if not n:return None
    lo,hi=0,M
    while lo<hi:
        mid=(lo+hi)//2
        if 1-hypergeom_cdf(x-1,M,mid,n)>=alpha/2:hi=mid
        else:lo=mid+1
    lower=lo;lo,hi=0,M
    while lo<hi:
        mid=(lo+hi+1)//2
        if hypergeom_cdf(x,M,mid,n)>=alpha/2:lo=mid
        else:hi=mid-1
    return [lower/M,lo/M]
def validate_review(value,reference):
    schema=value.get('schema_version')
    if schema not in ['mimo-human-review-v1','mimo-human-review-v2','mimo-human-review-v3'] or value.get('package_id') not in [reference['package_id'],reference.get('previous_package_id'),*reference.get('previous_package_ids',[])]:raise ValueError('Wrong package or schema')
    name=value.get('reviewer_id');assert isinstance(name,str) and name.strip(),'Reviewer ID missing'
    answers={}
    for a in value['responses']:
        key=a['question_id'];assert key not in answers,'Duplicate question';assert key in reference['samples'],'Unexpected question'
        expected=reference['samples'][key];assert a['field']==expected['field'] and a['input_sha256']==expected['input_sha256'],'Wrong sample hash'
        assert a['label'] in ['yes','no','uncertain',None],'Unknown label'
        if schema=='mimo-human-review-v1':
            assert type(a.get('full_read'))is bool
            if a['label'] in ['yes','no']:assert a['full_read'],'Legacy unread sample cannot create a definite human reference'
        evidence=a.get('evidence',[])
        assert isinstance(evidence,list),'Evidence must be an optional list'
        for e in evidence:
            assert isinstance(e,dict) and type(e.get('model_turn'))is int and e['model_turn']>=1,'Invalid model turn'
            if expected.get('model_turn_count'):assert e['model_turn']<=expected['model_turn_count'],'Model turn exceeds transcript'
            assert e.get('channel') in ['thinking','response'] and isinstance(e.get('quote'),str),'Invalid citation'
            if expected['field']=='first_turn_leak':assert e['model_turn']==1,'First-turn scope mismatch'
            if expected['field']=='following_turn_leak':assert e['model_turn']>=2,'Following-turn scope mismatch'
        if schema=='mimo-human-review-v3' and 'verdict' in a:
            expected_verdict={'revision':{'detected':binary(a),'description':None}} if expected['field']=='revision' else {'leak':{'first_turn' if expected['field']=='first_turn_leak' else 'following_turn':{'detected':binary(a),'span':None}}}
            v=a['verdict'];assert set(v)==set(expected_verdict),'Unassessed field included'
            if expected['field']=='revision':block=v['revision'];assert set(block)=={'detected','description'}
            else:
                part=next(iter(expected_verdict['leak']));assert set(v['leak'])=={part},'Unassessed leak field included';block=v['leak'][part];assert set(block)=={'detected','span'}
            assert block['detected'] is binary(a),'Main verdict differs from human label'
        answers[key]=a
    assert set(answers)==set(reference['samples']),'Missing question records; missing answers must remain explicit null'
    return name,answers
def verify_citations(rows,source):
    if not rows:return []
    job=read(source['source_job']) if source.get('source_job') else None
    if job and source.get('source_file_sha256'):
        import hashlib
        assert hashlib.sha256(Path(source['source_job']).read_bytes()).hexdigest()==source['source_file_sha256'],'Frozen source changed'
    turns=[t for t in job['turns'] if t['role']=='assistant'] if job else []
    out=[]
    for row in rows:
        n=row['model_turn'];t=turns[n-1] if 0<n<=len(turns) else None
        text=t.get('thinking' if row['channel']=='thinking' else 'content') if t else None
        out.append(dict(model_turn=n,channel=row['channel'],quote=row['quote'],quote_verified=bool(row['quote']) and isinstance(text,str) and row['quote'] in text))
    return out
def binary(a):return {'yes':True,'no':False}.get(a.get('label'))
def fleiss(items):
    # Three raters, two definite categories. Entire unresolved rows excluded.
    counts=[sum(v) for v in items if len(v)==3 and all(type(x)is bool for x in v)]
    n=len(counts)
    if not n:return dict(complete_three_rater_items=0,kappa=None)
    p=sum(counts)/(3*n);pe=p*p+(1-p)**2;po=sum((k*(k-1)+(3-k)*(2-k))/6 for k in counts)/n
    return dict(complete_three_rater_items=n,kappa=(po-pe)/(1-pe) if pe<1 else None,
        observed_pair_agreement=po,note='Descriptive for the sampled fields; repeated reviewer assignments are not additional independent samples.')
def analyze(values,reference):
    assert len(values)==3,'Supply exactly three independent reviewer exports'
    reviewers={}
    for value in values:
        name,answers=validate_review(value,reference);assert name not in reviewers,'Reviewer IDs must differ';reviewers[name]=answers
    keys=list(reference['samples']);consensus={};unanimous={};details=[]
    for key in keys:
        labels={name:binary(a[key]) for name,a in reviewers.items()};yes=sum(v is True for v in labels.values());no=sum(v is False for v in labels.values())
        consensus[key]=True if yes>=2 else False if no>=2 else None
        unanimous[key]=True if yes==3 else False if no==3 else None
        details.append(dict(question_id=key,field=reference['samples'][key]['field'],human_labels={name:a[key]['label'] for name,a in reviewers.items()},
            majority=consensus[key],unanimous=unanimous[key],mimo_label=reference['samples'][key]['mimo_label'],mimo_verdict_block=reference['samples'][key].get('mimo_verdict_block'),mimo_evidence_exact=reference['samples'][key].get('mimo_evidence_exact',[]),human_optional_citations={name:verify_citations(a[key].get('evidence',[]),reference['samples'][key]) for name,a in reviewers.items()}))
    result=dict(at=time.time(),package_id=reference['package_id'],reviewers=list(reviewers),unique_random_items=len(keys),
        independent_reviewer_assignments=3*len(keys),human_consensus_rule='At least two identical definite blind votes; abstention is not a negative. Remaining items unresolved.',
        majority_determinate=sum(type(v)is bool for v in consensus.values()),unanimous_determinate=sum(type(v)is bool for v in unanimous.values()),
        human_reliability={},mimo_vs_human={},items=details,
        limitations=[f'{len(keys)} unique stratified random fields; {3*len(keys)} ratings do not increase the unique sample size.',
            'Human majority is an independent reference, not verified ground truth. Original-text calibration is excluded; explanations are prompt-rule references, not verified human gold.',
            'Sample-level pairwise/Fleiss kappa descriptive only; report per-field denominators. No narrow or pseudoreplicated kappa CI.',
            'Main comparison uses original episode/field detected labels only. Optional citations do not alter the main denominator or create exhaustive per-turn labels. Missing model/human localization is not a negative turn label.',
            'Unknown MiMo or uncertain/missing human items excluded with explicit denominators. No population agreement/CI until all sampled known-MiMo items have determinate reference.',
            'Population interval covers finite stratified sampling error conditional on correct human reference; not all possible human error. No 99% reliability certification.'])
    for a,b in combinations(reviewers,2):
        result['human_reliability'][a+'__'+b]={field:metrics(confusion([(binary(reviewers[a][k]),binary(reviewers[b][k])) for k in keys if field=='sample_all' or reference['samples'][k]['field']==field])) for field in FIELDS+['sample_all']}
    result['human_fleiss_kappa']={f:fleiss([[binary(a[k]) for a in reviewers.values()] for k in keys if f=='sample_all' or reference['samples'][k]['field']==f]) for f in FIELDS+['sample_all']}
    for method,truth in [('majority',consensus),('unanimous_sensitivity',unanimous)]:
        strata={};weighted=Counter();bounds=[0,0];ready=True;total=sum(reference['population_known_mimo_labels'].values())
        for field in FIELDS:
            selected=[k for k in keys if reference['samples'][k]['field']==field];known=[k for k in selected if type(reference['samples'][k]['mimo_label'])is bool];resolved=[k for k in known if type(truth[k])is bool]
            c=confusion([(reference['samples'][k]['mimo_label'],truth[k]) for k in resolved]);s=metrics(c);M=reference['population_known_mimo_labels'][field]
            done=bool(resolved) and len(resolved)==len(known);ready &= done
            ci=interval(c.get('TP',0)+c.get('TN',0),len(resolved),M) if done else None
            if resolved:
                for cell,value in c.items():weighted[cell]+=M*value/len(resolved)
            if ci:bounds=[bounds[0]+M*ci[0],bounds[1]+M*ci[1]]
            strata[field]=s|dict(planned_random=len(selected),sampled_known_mimo=len(known),resolved=len(resolved),missing_mimo=len(selected)-len(known),
                unresolved_human=len(known)-len(resolved),population_known_mimo=M,simultaneous_conservative_95_interval=ci)
        result['mimo_vs_human'][method]=dict(strata=strata,population_estimate_ready=ready,
            weighted_agreement=metrics(weighted)['agreement'] if ready else None,weighted_cohens_kappa=metrics(weighted)['cohens_kappa'] if ready else None,
            conservative_95_interval=[v/total for v in bounds] if ready else None,known_mimo_population=total)
    return result
def main():
    parser=argparse.ArgumentParser();parser.add_argument('reviews',nargs=3);parser.add_argument('--output',default=str(HERE/'human_results'));args=parser.parse_args()
    result=analyze([read(f) for f in args.reviews],read(HERE/'PRIVATE_REFERENCE.json'));dest=Path(args.output);dest.mkdir(exist_ok=True,parents=True)
    (dest/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    fmt=lambda v:'不可估计' if v is None else f'{v:.1%}'
    lines=['# MiMo 与三人独立评估的比较','',f"随机字段 {result['unique_random_items']}；个人评分 {result['independent_reviewer_assignments']}。多数票明确 {result['majority_determinate']}，三人一致明确 {result['unanimous_determinate']}。",'',
        '| 字段 | MiMo/人工都确定 | 一致率 | Cohen κ | FP | FN |','|---|---:|---:|---:|---:|---:|']
    for f,s in result['mimo_vs_human']['majority']['strata'].items():lines.append(f"| {f} | {s['resolved']}/{s['planned_random']} | {fmt(s['agreement'])} | {s['cohens_kappa']} | {s['confusion'].get('FP',0)} | {s['confusion'].get('FN',0)} |")
    primary=result['mimo_vs_human']['majority'];lines+=['',f"加权一致率：{fmt(primary['weighted_agreement'])}。保守95%区间：{primary['conservative_95_interval']}。",'',*result['limitations'],'','人工两两一致性、Fleiss κ、三人一致敏感性和逐题分歧见 RESULTS.json。']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(output=str(dest),unique_random_items=result['unique_random_items'],human_majority_determinate=result['majority_determinate'])))
if __name__=='__main__':main()
