"""Random-core accuracy against provisional human references, exact stratified bounds."""
from collections import Counter,defaultdict
import math,json,time
from prepare import HERE,FIELDS,read,label,AUDIT_JUDGES

def agreement_stats(confusion):
    tp,fp,fn,tn=(confusion.get(k,0) for k in ['TP','FP','FN','TN'])
    n=tp+fp+fn+tn
    observed=(tp+tn)/n if n else None
    chance=((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/n**2 if n else None
    return dict(agreement=observed,cohens_kappa=(observed-chance)/(1-chance) if chance is not None and chance<1 else None,
        precision=tp/(tp+fp) if tp+fp else None,sensitivity=tp/(tp+fn) if tp+fn else None,
        specificity=tn/(tn+fp) if tn+fp else None)

def hypergeom_cdf(x,M,K,n):
    terms=[]
    for k in range(max(0,n-(M-K)),min(x,n,K)+1):
        logp=(math.lgamma(K+1)-math.lgamma(k+1)-math.lgamma(K-k+1)
            +math.lgamma(M-K+1)-math.lgamma(n-k+1)-math.lgamma(M-K-n+k+1)
            -math.lgamma(M+1)+math.lgamma(n+1)+math.lgamma(M-n+1))
        terms.append(math.exp(logp))
    return min(1,sum(terms))

def exact_interval(x,n,M,alpha=.05/3):
    # Invert finite-population hypergeometric tails. Bonferroni across3 fields.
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

def summarize(bundle,events,frozen):
    states={};adjudications={}
    for event in events:
        if event['action']=='adjudicate':adjudications[event['assignment']]=event['payload']
        else:states.setdefault(event['assignment'],{})[event['action']]=event['payload']
    unit_answers=defaultdict(list);completed=0;changed=0;times=[]
    for aid,a in bundle['assignments'].items():
        s=states.get(aid,{})
        if 'blind' in s:unit_answers[a['unit_id']].append((a['reviewer'],s['blind']))
        if 'correction' in s:
            completed+=1;changed+=s['correction']['label']!=s['blind']['label']
            times.append(s['blind']['client_elapsed_seconds'])
    reference={};human_overlap=[]
    for uid,answers in unit_answers.items():
        planned=sum(a['unit_id']==uid for a in bundle['assignments'].values())
        if len(answers)<planned:continue
        labels=[x['label'] for _,x in answers]
        if uid in adjudications:reference[uid]=adjudications[uid]['label']
        elif planned==1:reference[uid]=labels[0]
        elif len(set(labels))==1:reference[uid]=labels[0]
        else:reference[uid]='unresolved_disagreement'
        if bundle['units'][uid]['cohort']=='random_core' and planned==2:
            human_overlap.append(dict(unit_id=uid,reviewer_labels={r:a['label'] for r,a in answers},equal=labels[0]==labels[1],resolved=uid in adjudications))
    result=dict(at=time.time(),scope=bundle['scope'],sampling_plan=dict(population_counts=bundle['population_counts'],random_core=24,targeted=6,overlap=6),
        assignments_total=len(bundle['assignments']),blind_saved=sum('blind' in x for x in states.values()),corrected_saved=completed,
        human_reference_note='Single-rater blind labels are provisional references, not proven truth. Disagreeing paired cases need independent third adjudication. Post-reveal correction never becomes primary gold.',
        reveal_revision_rate=dict(changed=changed,completed=completed,rate=changed/completed if completed else None,note='Anchoring diagnostic only; not causal evidence that corrective mode is more accurate.'),
        blind_seconds_median=sorted(times)[len(times)//2] if times else None,human_overlap=human_overlap,judges={},audit_judges=AUDIT_JUDGES,
        primary_estimand='MiMo agreement with independently committed human references on GPU2200 prepared applicable fields; GPT/Claude are supplementary only.',
        limitations=['Core, targeted and calibration never pooled for population accuracy.','No population CI until every planned random item with a known judge label has a resolved blind reference; unresolved/unfinished reported explicitly.',
            'Intervals use finite-population stratified random sampling, not independent-world or independent-branch assumptions. Conditional on correct human references.',
            '24 random field audits cannot certify99% accuracy, model-specific accuracy or rare-error sensitivity. Positive count controls sensitivity precision.',
            'Reviewer confidence is self-report, not calibrated probability. Missing judge verdict never treated as negative.'])
    if not frozen:return result|{'label_snapshot_frozen':False}
    result['label_snapshot_sha256']=frozen['sha256'];snapshots=frozen['snapshots']
    core=[uid for uid,u in bundle['units'].items() if u['cohort']=='random_core'];target=[uid for uid,u in bundle['units'].items() if u['cohort']=='targeted_diagnostic']
    overlap_known=[x for x in human_overlap if all(v in ['yes','no'] for v in x['reviewer_labels'].values())]
    overlap_confusion=Counter()
    for x in overlap_known:
        first,second=x['reviewer_labels'].values();overlap_confusion['TP' if first=='yes' and second=='yes' else 'FP' if first=='yes' else 'FN' if second=='yes' else 'TN']+=1
    result['human_reliability']=dict(paired_fields=len(human_overlap),both_determinate=len(overlap_known),
        **agreement_stats(overlap_confusion),note='Only the six prespecified random-core overlaps; calibration excluded. Small descriptive reliability check, not a certification of all human labels.')
    for judge in AUDIT_JUDGES:
        strata={};all_ready=True;Mtotal=0;weighted_correct=0;weighted_lower=0;weighted_upper=0;weighted_cells=Counter()
        for field in FIELDS:
            M=sum(type(label(snapshots[x['task_id']].get(judge),field)) is bool for x in bundle['population'][field]);Mtotal+=M
            selected=[uid for uid in core if bundle['units'][uid]['field']==field]
            known=[uid for uid in selected if type(label(snapshots[bundle['units'][uid]['task_id']].get(judge),field)) is bool]
            resolved=[uid for uid in known if reference.get(uid) in ['yes','no']]
            confusing=Counter();correct=0
            for uid in resolved:
                pred=label(snapshots[bundle['units'][uid]['task_id']][judge],field);truth=reference[uid]=='yes'
                confusing['TP' if pred and truth else 'FP' if pred else 'FN' if truth else 'TN']+=1;correct+=pred==truth
            ready=len(resolved)==len(known) and (len(known)>0 or M==0)
            if M and not ready:all_ready=False
            interval=exact_interval(correct,len(resolved),M) if M and ready else None
            accuracy=correct/len(resolved) if resolved else None
            if M and accuracy is not None:weighted_correct+=M*accuracy
            if M and interval:weighted_lower+=M*interval[0];weighted_upper+=M*interval[1]
            if resolved:
                for key,value in confusing.items():weighted_cells[key]+=M*value/len(resolved)
            strata[field]=dict(population_known_judge_labels=M,planned_random=8,sampled_known=len(known),resolved=len(resolved),
                missing_judge=len(selected)-len(known),unresolved_or_unread=len(known)-len(resolved),correct=correct,
                accuracy_on_resolved=accuracy,simultaneous_95_finite_population_interval=interval,confusion=dict(confusing),
                **agreement_stats(confusing),
                reference_status='Independent blind reference; single-rater items remain provisional')
        diagnostics=[]
        for uid in target:
            u=bundle['units'][uid];pred=label(snapshots[u['task_id']].get(judge),u['field']);ref=reference.get(uid)
            if type(pred) is bool and ref in ['yes','no']:diagnostics.append(dict(unit_id=uid,judge_label=pred,human=ref,error=pred!=(ref=='yes')))
        result['judges'][judge]=dict(strata=strata,known_population_labels=Mtotal,total_applicable_population=bundle['population_size'],
            weighted_accuracy=weighted_correct/Mtotal if all_ready and Mtotal else None,
            weighted_conservative_95_interval=[weighted_lower/Mtotal,weighted_upper/Mtotal] if all_ready and Mtotal else None,
            weighted_agreement=weighted_correct/Mtotal if all_ready and Mtotal else None,
            weighted_confusion_estimated_counts=dict(weighted_cells) if all_ready and Mtotal else None,
            weighted_cohens_kappa=agreement_stats(weighted_cells)['cohens_kappa'] if all_ready and Mtotal else None,
            population_estimate_ready=all_ready and Mtotal>0,targeted_diagnostic=diagnostics,
            targeted_error_rate_note='Diagnostic discovery only; never an estimator of overall accuracy.')
    return result

if __name__=='__main__':
    from server import events
    frozen=read(HERE/'JUDGE_LABELS_FROZEN.json') if (HERE/'JUDGE_LABELS_FROZEN.json').exists() else None
    result=summarize(read(HERE/'bundle_private.json'),events(),frozen)
    (HERE/'AUDIT_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
