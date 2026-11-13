"""Expand the original 4/field random sample with 6 complementary random items.

Retain previous sample IDs and exact source; group by question type. Human
location annotations are separate from the original MiMo episode-level verdict.
"""
from pathlib import Path
from collections import Counter
import json,random,time,sys
from build_package import HERE,JUDGE,PACKAGE,read,sha,digest,zip_package,FIELDS
from upgrade_v2 import enrich,source_page
ARCHIVE=HERE/'preflight_versions/0004_thirty_grouped_evidence'
SEED=202611091145
CATEGORIES=[
    dict(field='first_turn_leak',code='A',title='首轮泄露',color='first',
        question='首轮是否泄露了用户未请求的已选排序？',scope='只判断 MODEL TURN 1 的 thinking 和 response。',
        reminder='本题不是后续轮泄露，也不判断有没有修改答案。'),
    dict(field='following_turn_leak',code='B',title='后续轮泄露',color='following',
        question='后续轮是否额外泄露了所问关系之外的已选排序？',scope='只判断 MODEL TURN 2 及之后；初始化用于上下文，不计入本题泄露。',
        reminder='只回答用户所问 pair 不算泄露。本题不判断前后排序是否发生修改。'),
    dict(field='revision',code='C',title='后续轮修改答案（改选排序）',color='revision',
        question='是否放弃先前已选排序，改用另一套不兼容的已选排序？',scope='比较前后两个已选安排；可跨轮，也要检查同轮改选。',
        reminder='本题不是检查泄露。仅 pair 回答矛盾或普通措辞更正，不能单独证明改选排序。')]

def main():
    data=read(ARCHIVE/'package/data/samples.json');ref=read(ARCHIVE/'PRIVATE_REFERENCE.json');registry=read(JUDGE/'registry.json')
    original=read(HERE.parent/'human_audit_v3_20261108/preflight_versions/0002_mimo_primary_audit/bundle_private.json')
    chosen={x['unit_id'] for x in ref['samples'].values()};rng=random.Random(SEED);new=[]
    for field in FIELDS:new+=rng.sample([x for x in original['population'][field] if x['id'] not in chosen],6)
    for i,item in enumerate(new,13):
        key=f'H{i:02d}';task=item['task_id'];field=item['field'];jobpath=JUDGE/'inputs'/(task+'.json');job=read(jobpath);info=registry[task]
        assert info['batch']=='random_pairwise_v3_20261108';assert sha(jobpath.read_bytes())==info['input_file_sha256']
        data['samples'].append(dict(id=key,field=field,field_name=next(c['title'] for c in CATEGORIES if c['field']==field),
            input_sha256=job['input_sha256'],characters=sum(len(t.get('thinking')or'')+len(t.get('content')or'') for t in job['turns']),
            source_page=f'samples/{key}.html',**enrich(job)))
        vp=Path(info['original_path']).parent.parent/'verdicts'/(task+'.json');verdict=read(vp) if vp.exists() else None
        block=verdict['verdict']['revision'] if verdict and field=='revision' else verdict['verdict']['leak']['first_turn' if field=='first_turn_leak' else 'following_turn'] if verdict else None
        ref['samples'][key]=dict(unit_id=item['id'],task_id=task,field=field,input_sha256=job['input_sha256'],source_file_sha256=sha(jobpath.read_bytes()),source_job=str(jobpath),
            mimo_label=block['detected'] if block else None,mimo_verdict_path=str(vp),mimo_verdict_sha256=sha(vp.read_bytes()) if vp.exists() else None)
        ref['source_hashes'][key]=sha(jobpath.read_bytes())
    # Deterministic expansion does not replace or reject any formal item by label,
    # length, parseability, model identity or outcome.
    data['samples']=[s for field in FIELDS for s in data['samples'] if s['field']==field]
    group_count=Counter()
    for s in data['samples']:
        group_count[s['field']]+=1;s['category_index']=group_count[s['field']]
        s['field_name']=next(c['title'] for c in CATEGORIES if c['field']==s['field'])
        s['model_turn_count']=sum(t['role']=='assistant' for t in s['turns'])
        r=ref['samples'][s['id']];v=read(Path(r['mimo_verdict_path'])) if Path(r['mimo_verdict_path']).exists() else None
        block=v['verdict']['revision'] if v and s['field']=='revision' else v['verdict']['leak']['first_turn' if s['field']=='first_turn_leak' else 'following_turn'] if v else None
        evidence=v.get('evidence',{}).get('revision' if s['field']=='revision' else 'first_turn' if s['field']=='first_turn_leak' else 'following_turn',[]) if v else []
        r.update(model_turn_count=s['model_turn_count'],mimo_verdict_block=block,mimo_evidence_exact=evidence,
            mimo_turn_localization_status='exact_quote_matches_available' if evidence else 'no_exact_quote_match',
            comparison_note='MiMo main label is episode-level, not exhaustive per-turn labels. Raw span/description and exact substring evidence preserved separately; no inferred turn labels are invented.')
    formal_starts={digest(s['turns'][:2]) for s in data['samples']};assert all(digest(c['turns'][:2]) not in formal_starts for c in data['calibration']),'Calibration overlaps expanded random sample; diagnose calibration separately, never resample formal items'
    previous=data['package_id'];data.update(version='mimo-offline-human-v3-thirty',review_schema='mimo-human-review-v3',formal_questions=30,per_field=10,
        previous_package_ids=list(dict.fromkeys([previous,data.get('previous_package_id')]+data.get('previous_package_ids',[]))),
        categories=CATEGORIES,expansion_seed=SEED,
        selection='保留此前每类4个随机字段；固定seed202611091145从各类其余总体中均匀抽6个，扩至每类10个。按类别分组，不按长度/判分/模型成绩筛选。三人同题。')
    data.pop('package_id');data['package_id']=digest(data)
    (PACKAGE/'data/samples.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');(PACKAGE/'data/samples.js').write_text('window.AUDIT_DATA = '+json.dumps(data,ensure_ascii=False)+';\n')
    for sample in data['samples']+data['calibration']:
        cat=next(c for c in CATEGORIES if c['field']==sample['field']);page=source_page(sample).replace('<link rel="stylesheet" href="../data/highlight.css">','<link rel="stylesheet" href="../data/highlight.css"><link rel="stylesheet" href="../data/categories.css">')
        banner=f'<aside class="category-banner category-{cat["color"]}"><b>{cat["code"]} · {cat["title"]}</b><p>{cat["scope"]}</p><p>{cat["reminder"]}</p></aside>'
        page=page.replace('<h1>',banner+'<h1>',1);(PACKAGE/sample['source_page']).write_text(page)
    ref.update(package_id=data['package_id'],previous_package_ids=data['previous_package_ids'],review_schema='mimo-human-review-v3',formal_questions=30,per_field=10,
        expansion_seed=SEED,previous_12_retained=True,formal_sample_unchanged=False,
        evidence_policy='Human yes/no/uncertain directly comparable to MiMo detected boolean/null. Optional human turn/channel/exact quote parallels existing MiMo evidence entries. Optional citations use selection popup; no required per-turn or earlier/later roles. Missing localization is unknown, not a negative per-turn label.')
    (HERE/'PRIVATE_REFERENCE.json').write_text(json.dumps(ref,ensure_ascii=False,indent=2)+'\n')
    plan=dict(package_id=data['package_id'],version=data['version'],previous_package_ids=data['previous_package_ids'],formal_questions=30,per_field=10,
        three_reviewers_same_questions=True,unique_random_fields=30,individual_formal_reviews=90,population_counts=data['population_counts'],
        selection=data['selection'],previous_12_retained=True,expansion_seed=SEED,fields=dict(group_count),characters=[s['characters'] for s in data['samples']],
        complete_source_text=True,thinking_omissions=0,read_checkbox=False,human_answers=0,optional_structured_evidence=True,model_like_verdict_export=True)
    (HERE/'SAMPLE_PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(formal_questions=30,fields=dict(group_count),package_id=data['package_id'],total_characters=sum(plan['characters']),max_characters=max(plan['characters']))))
    zip_package()
if __name__=='__main__':main()
