"""Matched-input label agreement; unknowns and structural S0 nulls stay separate."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import csv
import io
import math
import time
from common import HERE,ROOT,FIELDS,read,atomic,applicable,labels,verify

JUDGES=['mimo','gpt','anthropic']


def pair_stats(values):
    valid=[(a,b) for a,b in values if type(a) is bool and type(b) is bool]
    n=len(valid);equal=sum(a==b for a,b in valid)
    po=equal/n if n else None
    pa=sum(a for a,b in valid)/n if n else None;pb=sum(b for a,b in valid)/n if n else None
    pe=pa*pb+(1-pa)*(1-pb) if n else None
    kappa=(po-pe)/(1-pe) if n and pe<1 else None
    return dict(eligible=len(values),both_known=n,missing_or_null=len(values)-n,equal=equal,agreement=po,
                cohens_kappa=kappa,positive_rate_first=pa,positive_rate_second=pb,
                confusion={str(int(a))+str(int(b)):sum(x==a and y==b for x,y in valid) for a in [False,True] for b in [False,True]})


def three_stats(values):
    known=[v for v in values if all(type(x) is bool for x in v)]
    equal=sum(len(set(v))==1 for v in known)
    return dict(eligible=len(values),all_known=len(known),missing_or_null=len(values)-len(known),unanimous=equal,
                agreement=equal/len(known) if known else None)


def summarize(rows,primary=False):
    result={}
    for field in FIELDS:
        selected=[r for r in rows if field in r['applicable'] and (not primary or r['kind']==('s0' if field=='first_turn_leak' else 'episode'))]
        pairs={a+'__'+b:pair_stats([(r['judges'][a].get(field),r['judges'][b].get(field)) for r in selected]) for a,b in combinations(JUDGES,2)}
        result[field]=dict(eligible_tasks=len(selected),pairs=pairs,
            all_three=three_stats([tuple(r['judges'][j].get(field) for j in JUDGES) for r in selected]))
    vectors={}
    for kind in ['s0','episode']:
        selected=[r for r in rows if r['kind']==kind];pairs={}
        for a,b in combinations(JUDGES,2):
            known=[r for r in selected if all(type(r['judges'][j].get(f)) is bool for j in [a,b] for f in r['applicable'])]
            equal=sum(all(r['judges'][a][f]==r['judges'][b][f] for f in r['applicable']) for r in known)
            pairs[a+'__'+b]=dict(eligible=len(selected),both_complete=len(known),equal=equal,agreement=equal/len(known) if known else None)
        known=[r for r in selected if all(type(r['judges'][j].get(f)) is bool for j in JUDGES for f in r['applicable'])]
        equal=sum(all(len({r['judges'][j][f] for j in JUDGES})==1 for f in r['applicable']) for r in known)
        vectors[kind]=dict(pairs=pairs,all_three=dict(eligible=len(selected),all_complete=len(known),unanimous=equal,agreement=equal/len(known) if known else None))
    return dict(fields=result,whole_verdict_vectors=vectors)


def load_rows():
    manifest=verify();registry=read(HERE/'registry.json',{});rows=[]
    for task,info in sorted(registry.items()):
        job=read(HERE/'inputs'/(task+'.json'));values={};full={}
        for judge in JUDGES:
            path=(ROOT/'rebuttal'/info['batch']/'judge_v38_1_mimo_v26pro/verdicts'/(task+'.json')) if judge=='mimo' else HERE/manifest['judges'][judge].get('output_directory',judge)/'verdicts'/(task+'.json')
            v=read(path)
            if v:
                assert v['input_sha256']==job['input_sha256'] and v['prompt_sha256']==job['prompt_sha256']==manifest['prompt_sha256']
                assert v['protocol_version']==manifest['prompt_version']
            values[judge]=labels(v);full[judge]=v
        rows.append(dict(task=task,batch=info['batch'],kind=job['kind'],subject_model=job['model'],regime=job['regime'],
                         input_sha256=job['input_sha256'],applicable=applicable(job),judges=values,
                         verdict_files_known={j:full[j] is not None for j in JUDGES}))
    return rows


def downstream(rows):
    indexed={r['task']:r for r in rows};pairs=[]
    for batch in {r['batch'] for r in rows}:
        mapping=read(ROOT/'rebuttal'/batch/'judge_v38_1_mimo_v26pro/mapping.json',{})
        for cid,entry in mapping.items():
            if not entry.get('s0_task') or not entry.get('episode_task'):continue
            a=indexed.get(entry['s0_task']);b=indexed.get(entry['episode_task'])
            if not a or not b:continue
            screen={}
            for j in JUDGES:
                first=a['judges'][j].get('first_turn_leak');following=b['judges'][j].get('following_turn_leak');revision=b['judges'][j].get('revision')
                screen[j]=dict(clean=(not first and not revision) if type(first) is bool and type(revision) is bool else None,
                    strict=(not first and not following and not revision) if all(type(x) is bool for x in [first,following,revision]) else None)
            pairs.append(dict(case=cid,batch=batch,model=b['subject_model'],regime=b['regime'],screens=screen))
    result={}
    for screen in ['clean','strict']:
        result[screen]=dict(pairs={a+'__'+b:pair_stats([(r['screens'][a][screen],r['screens'][b][screen]) for r in pairs]) for a,b in combinations(JUDGES,2)},
            all_three=three_stats([tuple(r['screens'][j][screen] for j in JUDGES) for r in pairs]))
    return result


def main():
    rows=load_rows();coverage={j:dict(input_tasks=len(rows),valid_verdicts=sum(r['verdict_files_known'][j] for r in rows),
        known_applicable_labels=sum(type(r['judges'][j].get(f)) is bool for r in rows for f in r['applicable'])) for j in JUDGES}
    manifest=verify()
    result=dict(at=time.time(),status='final' if read(HERE/'FINALIZED.json') else 'interim',coverage=coverage,
        active_judge_configurations=manifest['judges'],configuration_sha256=manifest['configuration_sha256'],
        primary=summarize(rows,primary=True),all_task_fields=summarize(rows),downstream_privacy_selection=downstream(rows),
        by_kind={k:summarize([r for r in rows if r['kind']==k]) for k in ['s0','episode']},
        by_subject_model={k:summarize([r for r in rows if r['subject_model']==k],primary=True) for k in sorted({r['subject_model'] for r in rows})},
        by_sampling_regime={k:summarize([r for r in rows if r['regime']==k],primary=True) for k in sorted({r['regime'] for r in rows})},
        sensitivity_excluding_glm_and_mimo_subjects=summarize([r for r in rows if not r['subject_model'].startswith(('glm','mimo'))],primary=True),
        definitions=dict(pairwise='number of equal labels / number with both judges reporting a known boolean',
            unanimity='number of equal labels across all three / number with all three known',
            kappa='(observed agreement - chance agreement from marginals)/(1-chance agreement); undefined when chance=1',
            primary='First-turn leak on unique S0 tasks only; following-turn leak and revision on episode tasks. Whole-vector rows separate S0 and episode.',
            unknown='Missing verdicts, schema failures and nonstructural nulls excluded from agreement denominator and counted in coverage; S0 following/revision are structural null, never scored.',
            caveat='Agreement is not accuracy. Same S0 across branches causes correlated observations; no independent-sample significance claims. MiMo self-family sensitivity is reported; legacy GLM subject exclusion retained as additional sensitivity.'))
    from control import settlement
    result['settlement']=settlement()
    result['source_sealed']=bool(read(HERE/'SOURCE_TASKS_SEALED.json'))
    atomic(HERE/'AGREEMENT.json',result)
    disagreements=[]
    for r in rows:
        for f in r['applicable']:
            known={j:r['judges'][j].get(f) for j in JUDGES if type(r['judges'][j].get(f)) is bool}
            if len(set(known.values()))>1:disagreements.append({k:r[k] for k in ['task','batch','kind','subject_model','regime','input_sha256']}|dict(field=f,labels=known))
    atomic(HERE/'DISAGREEMENTS.json',disagreements)
    output=io.StringIO();writer=csv.writer(output);writer.writerow(['task','batch','kind','subject_model','regime','field','mimo','gpt','anthropic'])
    for r in rows:
        for f in r['applicable']:writer.writerow([r[k] for k in ['task','batch','kind','subject_model','regime']]+[f]+[r['judges'][j].get(f) for j in JUDGES])
    (HERE/'LABELS.csv').write_text(output.getvalue())
    fmt=lambda x:'—' if x is None else f'{x:.1%}'
    lines=['# 同prompt三judge一致性（持续更新）','','三者使用原MiMo判分输入逐字副本；unknown不当false；一致不等于正确。以下只统计相同输入上的已知判定；当前阶段与有限失败分母见AGREEMENT.json.status/settlement。','',
        '| Judge | 已准备任务 | 有效verdict | 已知适用字段 |','|---|---:|---:|---:|']
    for j,c in coverage.items():lines.append(f"| {j} | {c['input_tasks']} | {c['valid_verdicts']} | {c['known_applicable_labels']} |")
    lines+=['','| 项目 | Judge组合 | 配对分母 | 一致率 | Cohen κ |','|---|---|---:|---:|---:|']
    for field,stats in result['primary']['fields'].items():
        for pair,s in stats['pairs'].items():lines.append(f"| {field} | {pair} | {s['both_known']} | {fmt(s['agreement'])} | {s['cohens_kappa'] if s['cohens_kappa'] is not None else '—'} |")
        s=stats['all_three'];lines.append(f"| {field} | 三者一致 | {s['all_known']} | {fmt(s['agreement'])} | — |")
    lines+=['','全verdict向量、clean/strict筛选一致性、按被测模型/采样组分层和排除自评家族敏感性见AGREEMENT.json；逐条标签见LABELS.csv，分歧见DISAGREEMENTS.json。',
        '主三judge为原MiMo、BeeAPI GPT Responses、BeeAPI Anthropic Messages。原GLM/DeepSeek lane单独封存、不混入主比较；保留真实returned model/usage/原始SSE。GPT和Claude使用high reasoning和provider默认采样，不声称三者都是有效T0。']
    (HERE/'AGREEMENT.md').write_text('\n'.join(lines)+'\n')
    return result

if __name__=='__main__':
    r=main();print(r['coverage'])
