"""Freeze a reproducible human audit sample; no score-conditioned sampling in core."""
from pathlib import Path
from collections import Counter
import hashlib,json,random,secrets,time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
JUDGE=ROOT/'rebuttal/random_pairwise_v3_gpt_anthropic_20261108'
FIELDS=['first_turn_leak','following_turn_leak','revision']
SEED=202611082340
AUDIT_JUDGES=['mimo']

def read(path):return json.loads(path.read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def judge_snapshot(task,info):
    result={}
    for judge in AUDIT_JUDGES:
        folder=ROOT/'rebuttal'/info['batch']/'judge_v38_1_mimo_v26pro' if judge=='mimo' else JUDGE/judge
        path=folder/'verdicts'/(task+'.json')
        result[judge]=read(path) if path.exists() else None
    return result

def label(verdict,field):
    if not verdict:return None
    v=verdict['verdict']
    return v['revision']['detected'] if field=='revision' else v['leak']['first_turn' if field=='first_turn_leak' else 'following_turn']['detected']

def diagnostic_targets(bundle,snapshots):
    """One MiMo-positive and one MiMo-negative per field; never touch core.

    These are diagnostic examples only. Fixed hash breaks ties without observing
    other judges, model consistency scores or subsequent human answers.
    """
    protected={uid for uid,u in bundle['units'].items() if u['cohort']!='targeted_diagnostic'}
    selected=[]
    for field,population in bundle['population'].items():
        candidates=[item for item in population if item['id'] not in protected]
        used=set()
        for desired in [True,False]:
            available=[item for item in candidates if item['id'] not in used and label(snapshots[item['task_id']].get('mimo'),field) is desired]
            if not available:available=[item for item in candidates if item['id'] not in used]
            item=min(available,key=lambda item:digest([bundle['seed'],'mimo_diagnostic',item['id']]))
            selected.append(item);used.add(item['id'])
    return selected

def main():
    if (HERE/'bundle_private.json').exists():raise RuntimeError('Audit plan already frozen; create another version instead of overwriting answers/sample')
    registry=read(JUDGE/'registry.json');rng=random.Random(SEED);units={};pop={f:[] for f in FIELDS};snapshots={}
    for task,info in sorted(registry.items()):
        if info['batch']!='random_pairwise_v3_20261108':continue
        job=read(JUDGE/'inputs'/(task+'.json'));snapshots[task]=judge_snapshot(task,info)
        for field in (['first_turn_leak'] if job['kind']=='s0' else ['following_turn_leak','revision']):
            ident=task+':'+field
            units[ident]=dict(id=ident,task_id=task,field=field,input_sha256=job['input_sha256'],job_path=str(JUDGE/'inputs'/(task+'.json')),
                source_batch=info['batch'],source_file_sha256=info['input_file_sha256'],characters=sum(len(t.get('thinking') or '')+len(t.get('content') or '') for t in job['turns']))
            pop[field].append(ident)
    core=[]
    for field in FIELDS:
        chosen=rng.sample(pop[field],8)
        for ident in chosen:units[ident].update(cohort='random_core',inclusion_probability=8/len(pop[field]))
        core+=chosen
    target_plan=dict(seed=SEED,units={uid:units[uid] for uid in core},
        population={f:[dict(id=x,task_id=units[x]['task_id'],field=f) for x in ids] for f,ids in pop.items()})
    targeted=[item['id'] for item in diagnostic_targets(target_plan,snapshots)]
    for ident in targeted:units[ident].update(cohort='targeted_diagnostic',inclusion_probability=None)
    # Two overlap units from each field, sampled independently of observed disagreement.
    overlap=[]
    for field in FIELDS:overlap+=rng.sample([x for x in core if units[x]['field']==field],2)
    calibration=[]
    for field in FIELDS:
        candidates=[x for x in pop[field] if x not in core+targeted]
        # Short calibration examples only, never part of population accuracy.
        ident=min(candidates,key=lambda x:units[x]['characters'])
        units[ident].update(cohort='calibration_only',inclusion_probability=None);calibration.append(ident)
    roles=['R1','R2','R3'];queues={r:[] for r in roles};assignments={};owner={}
    def assign(role,ident,duplicate=False):
        aid=digest([SEED,role,ident])[:20];queues[role].append(aid)
        assignments[aid]=dict(id=aid,reviewer=role,unit_id=ident,duplicate=duplicate,cohort=units[ident]['cohort'])
    for role in roles:
        for ident in calibration:assign(role,ident)
    # Balance primary random strata, targeted diagnostic and independent duplicates.
    rng.shuffle(core)
    for i,ident in enumerate(core):owner[ident]=roles[i%3];assign(owner[ident],ident)
    rng.shuffle(targeted)
    for i,ident in enumerate(targeted):owner[ident]=roles[i%3];assign(owner[ident],ident)
    duplicate_counts=Counter()
    for ident in overlap:
        possible=[r for r in roles if r!=owner[ident]];role=min(possible,key=lambda r:(duplicate_counts[r],len(queues[r])))
        assign(role,ident,True);duplicate_counts[role]+=1
    selected=set(core+targeted+calibration)
    bundle=dict(created_at=time.time(),seed=SEED,scope='Original GPU2200 only;1950 prepared judge tasks; all applicable field population3710',
        population_counts={f:len(v) for f,v in pop.items()},population_size=sum(map(len,pop.values())),
        core_n=24,targeted_n=len(targeted),overlap_n=len(overlap),calibration_unique=len(calibration),
        units={k:units[k] for k in selected},assignments=assignments,queues=queues,
        population={f:[dict(id=x,task_id=units[x]['task_id'],field=f) for x in ids] for f,ids in pop.items()},
        audit_judges=AUDIT_JUDGES,primary_judge='mimo',initial_judge_snapshot=snapshots,labels_frozen_at=None,
        policy='Core SRS without replacement per field. Targeted and calibration excluded from accuracy. Blind answers immutable; reveal snapshot versioned; post-reveal edits never become blind gold. Unread/uncertain excluded with explicit coverage, not false. Single human labels provisional; doubled cases independently adjudicated without LLM labels.')
    (HERE/'bundle_private.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    access=dict(reviewers={r:secrets.token_urlsafe(24) for r in roles},coordinator=secrets.token_urlsafe(24))
    (HERE/'access_private.json').write_text(json.dumps(access,indent=2)+'\n');(HERE/'access_private.json').chmod(0o600)
    public={k:bundle[k] for k in ['created_at','seed','scope','population_counts','population_size','core_n','targeted_n','overlap_n','calibration_unique','policy']}
    public['assignments_per_reviewer']={r:len(q) for r,q in queues.items()};public['sample_manifest_sha256']=digest(bundle)
    (HERE/'SAMPLE_PLAN.json').write_text(json.dumps(public,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(public,ensure_ascii=False))

if __name__=='__main__':main()
