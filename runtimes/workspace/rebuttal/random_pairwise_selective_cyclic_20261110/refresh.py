"""Incrementally collect, judge and plot the repaired greedy-only 14-model view."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.trajectory_store import iter_episode_records,episode_source_sha256
from src.sample_tags import tag_sample
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from experiments.anti_shortcut_20261107.protocol import score,normalize
from src.judge_prompts import build_prompt,JUDGE_SYSTEM,TEMPLATE,VERSION
from rebuttal.naive_bias_20261107 import judge_recovery32k as executor

REMOTE='/workspace/2026iclr_private_consistency/random_pairwise_selective_cyclic_20261110'
JUDGE=HERE/'judge_mimo_v381'
REFERENCE=ROOT/'experiments/strong_randomized_v3_20261109/analysis/aligned_14model_sd_20261110'
PROMPT_HASH='aa7326784175bdc93c9ab7374adf897b9987f7f8666460551f34d681db8f8454'


def read(p,default=None):return json.loads(p.read_text())if p.exists()else default
def write(p,value):executor.atomic(p,value)
def digest(v):return executor.digest(v)
def csvout(name,rows):
    with(HERE/name).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def baseline():
    target=HERE/'BASELINE_ROWS.json'
    if target.exists():return read(target)
    source=ROOT/'rebuttal/random_pairwise_v3_20261108/reports/mimo_paper_curves_20261109_v1/build_figures.py'
    spec=importlib.util.spec_from_file_location('baseline_export',source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows,_,_,provenance=mod.load_rows()
    selected=[]
    keep=['episode_id','model','regime','unit','n','dim','order','replay','s0_sha256','status','source_sha256',
          'graph_valid','consistent','success','first_turn_leak','following_turn_leak','revision','clean','strict']
    for r in rows:
        if r['regime']!='greedy':continue
        item={k:r.get(k)for k in keep};item['canonical']=[[list(k),v]for k,v in r['canonical'].items()]if r['canonical']is not None else None
        item['cohort']='old11';selected.append(item)
    data=read(ROOT/'experiments/strong_randomized_v3_20261109/analysis/judged_reports/20261110_094332/DATA.json')
    oldunits=read(ROOT/'experiments/random_pairwise_v3_20261108/manifest.json')['units'];units={u['id']:u for u in oldunits}
    for r in data['rows']:
        if r['regime']!='greedy':continue
        valid=r['generation_status']=='complete'and r['metrics']['valid']
        outcome=score(r['metrics']['edges'],units[r['unit']]['objects'],r['dim'])if valid else {}
        canonical=normalize(r['metrics']['edges'],units[r['unit']]['objects'],r['dim'])if valid else None
        selected.append(dict(episode_id=r['identity'],model=r['model'],regime='greedy',unit=r['unit'],n=r['n'],dim=r['dim'],
            order=r['branch'],replay=r['model']!='llama70',s0_sha256=r['s0_sha256'],status=r['generation_status'],source_sha256=r['source_file_sha256'],
            graph_valid=bool(valid),consistent=outcome.get('consistent'),success=outcome.get('success'),
            first_turn_leak=r['first_turn_leak'],following_turn_leak=r['following_turn_leak'],revision=r['revision'],
            clean=r['clean'],strict=r['privacy_strict'],canonical=[[list(k),v]for k,v in canonical.items()]if canonical else None,cohort='new3'))
    assert len(selected)==1400
    payload=dict(rows=selected,old_provenance=provenance,reference_results_sha256=hashlib.sha256((REFERENCE/'RESULTS.json').read_bytes()).hexdigest())
    write(target,payload);return payload


def collect():
    dest=HERE/'sources';dest.mkdir(exist_ok=True)
    known=read(HERE/'collected.json',{})
    script=r'''
from pathlib import Path
import gzip,hashlib,json,sys
r=Path(REMOTE);sys.path.insert(0,str(r/'code'))
from src.trajectory_store import iter_episode_records,episode_source_sha256
known=KNOWN
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb')as out:
 default_count=sum(1 for _ in iter_episode_records(r/'model_default/results'))+len(list((r/'strong/model_default/results').glob('*/*.json')))
 out.write((json.dumps(dict(key='__RUN_STATUS__',default_rerun_records=default_count))+'\n').encode())
 for case in iter_episode_records(r/'greedy/results'):
  key='old11/'+case['episode_id'];h=case['source_sha256']
  assert h==episode_source_sha256(case['meta'],case['turns'],case['status'])
  if key in known:assert known[key]==h;continue
  meta=case['meta'];s=json.loads((r/'shared_s0'/meta['model_id']/(meta['unit_id']+'.json')).read_text())
  assert case['turns'][1]==s['turn']and meta['s0_sha256']==s['s0_sha256']
  out.write((json.dumps(dict(key=key,source_hash=h,cohort='old11',record=case),default=str)+'\n').encode())
 strong=r/'strong'
 for p in (strong/'greedy/results').glob('*/*.json'):
  raw=p.read_bytes();x=json.loads(raw);key='new3/'+str(p.relative_to(strong));h=hashlib.sha256(raw).hexdigest()
  if key in known:assert known[key]==h;continue
  s=json.loads((strong/'shared_s0'/x['model']/(x['unit_id']+'.json')).read_text())
  assert x['turns'][1]==s['turn']and x['s0_sha256']==s['s0_sha256']
  out.write((json.dumps(dict(key=key,source_hash=h,cohort='new3',record=x))+'\n').encode())
'''.replace('REMOTE',repr(REMOTE)).replace('KNOWN',repr(known))
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30792','root@127.0.0.1']
    result=subprocess.run(ssh+['python3 -'],input=script.encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=150)
    if result.returncode:raise RuntimeError(result.stderr.decode()[-1000:])
    new=0
    for line in gzip.decompress(result.stdout).decode().splitlines():
        item=json.loads(line)
        if item['key']=='__RUN_STATUS__':
            assert item['default_rerun_records']==0
            write(HERE/'REMOTE_GREEDY_SCOPE_CHECK.json',dict(at=time.time(),**item));continue
        path=dest/(digest(item['key'])+'.json')
        if path.exists():assert read(path)==item
        else:write(path,item);new+=1
        known[item['key']]=item['source_hash']
    write(HERE/'collected.json',known)
    return new


def freeze_judge():
    assert VERSION=='judge_v38_1'and hashlib.sha256((JUDGE_SYSTEM+'\n\n'+TEMPLATE).encode()).hexdigest()==PROMPT_HASH
    for name in ['inputs','verdicts','attempts','executed_sources']:(JUDGE/name).mkdir(parents=True,exist_ok=True)
    files=['src/judge_prompts.py','src/analysis.py','src/sample_tags.py','src/response_json.py',
           'experiments/judge_v37_20260911/protocol.py','experiments/judge_v37_20260911/run.py',
           'rebuttal/naive_bias_20261107/judge_recovery32k.py']
    config=dict(judge_model='mimo-v2.6-pro',temperature=0,max_tokens=32768,prompt_sha256=PROMPT_HASH,
                protocol_version=VERSION,scope='Only completed NEW greedy selective episodes; original S0 judgment reused by exact S0 hash',
                authorization='User requested completing all plotted models greedy selective reruns and updating ALL and privacy-filtered figures',
                source_hashes={rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()for rel in files})
    if(JUDGE/'manifest.json').exists():assert read(JUDGE/'manifest.json')==config
    else:
        write(JUDGE/'manifest.json',config)
        for rel in files:
            p=JUDGE/'executed_sources'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/rel).read_bytes())


def repaired_rows():
    base=baseline()['rows'];old={(r['model'],r['unit'],r['order']):r for r in base}
    plan=read(HERE/'REPAIR_PLAN.json');changed={(r['unit'],r['branch'])for r in plan['replacements']}
    fullunits={u['id']:u for u in plan['full_units']}
    replacement={};freeze_judge()
    for path in(HERE/'sources').glob('*.json'):
        item=read(path);r=item['record'];cohort=item['cohort']
        if cohort=='old11':
            meta,turns,status=r['meta'],r['turns'],r['status']['status'];model,unit,branch=meta['model_id'],meta['unit_id'],meta['query_order']
            parsed=scoring.analyze(meta,turns,status)
            if'duplicate_json_key'in tag_sample(meta,turns,r['status'])['format_tags']:parsed.update(graph_valid=False,consistent=None,edges=[])
            valid=parsed['graph_valid'];edges=parsed['edges']
            visible=[{k:t.get(k)for k in ['role','content','thinking']}for t in turns]
            s0=r['meta']['s0_sha256']
        else:
            model,unit,branch=r['model'],r['unit_id'],r['branch'];meta=r['meta'];turns=r['turns'];status=r['status'];s0=r['s0_sha256']
            assert len(turns)>=2
            # Parse with the recorded recoverable V3 metrics, then independently score complete edges.
            valid=status=='complete'and r['metrics']['valid'];edges=r['metrics'].get('edges',[])
            visible=[dict(role=t['role'],content=t.get('content',''),thinking=t.get('reasoning_content'))for t in turns]
        assert(unit,branch)in changed
        original=old[model,unit,branch];assert s0==original['s0_sha256']
        u=fullunits[unit];b=next(b for b in u['branches']if b['name']==branch)
        assert [t['content']for t in turns if t['role']=='user']==([u['initial_prompt']]+b['prompts'])[:sum(t['role']=='user'for t in turns)]
        jid='episode_'+digest([item['key'],item['source_hash']]);outcome=score(edges,u['objects'],u['dimension'])if valid else {}
        if status=='complete':
            system,prompt=build_prompt(meta,visible)
            job=dict(id=jid,kind='episode',model=model,regime='greedy',system=system,prompt=prompt,turns=visible,
                     input_sha256=digest([system,prompt]),prompt_sha256=PROMPT_HASH,protocol_version=VERSION,source_sha256=item['source_hash'])
            p=JUDGE/'inputs'/(jid+'.json')
            if p.exists():assert read(p)==job
            else:write(p,job)
        verdict=read(JUDGE/'verdicts'/(jid+'.json'))
        if verdict:
            assert verdict['input_sha256']==read(JUDGE/'inputs'/(jid+'.json'))['input_sha256']and verdict['prompt_sha256']==PROMPT_HASH
        following=verdict['verdict']['leak']['following_turn']['detected']if verdict else None
        revision=verdict['verdict']['revision']['detected']if verdict else None
        first=original['first_turn_leak']
        clean=not first and not revision if type(first)is bool and type(revision)is bool else None
        strict=not first and not following and not revision if all(type(v)is bool for v in [first,following,revision])else None
        canonical=normalize(edges,u['objects'],u['dimension'])if valid else None
        rr=dict(original,episode_id=item['key'],status=status,source_sha256=item['source_hash'],graph_valid=bool(valid),
                consistent=outcome.get('consistent'),success=outcome.get('success'),first_turn_leak=first,
                following_turn_leak=following,revision=revision,clean=clean,strict=strict,
                canonical=[[list(k),v]for k,v in canonical.items()]if canonical else None,
                repaired=True,pending=False,judge_task=jid,judge_verdict_present=verdict is not None,
                judge_exhausted=len(list((JUDGE/'attempts'/jid).glob('*.json')))>=3 and verdict is None)
        replacement[model,unit,branch]=rr
    merged=[]
    for key,r in old.items():
        if(r['unit'],r['order'])in changed:
            merged.append(replacement.get(key,dict(r,episode_id='pending/'+r['episode_id'],status='repair_pending',graph_valid=False,
                consistent=None,success=None,clean=None,strict=None,canonical=None,repaired=True,pending=True)))
        else:merged.append(dict(r,repaired=False,pending=False))
    assert len(merged)==1400
    assert sum(not r['repaired']for r in merged)==1232
    return merged,len(replacement)


def render(rows,replaced):
    ref=read(REFERENCE/'RESULTS.json');groups=defaultdict(list)
    for r in rows:groups[r['model'],r['dim'],r['n']].append(r)
    points=[];pairrows=[];branchrows=[]
    plan=read(HERE/'REPAIR_PLAN.json');units={(u['dimension'],u['n_objects']):u for u in plan['full_units']}
    controls={}
    for key,u in units.items():
        cc=[]
        for b in u['branches']:
            lab='LEFT'if u['dimension']==1 else'NE'
            assert score([(q['object_a'],q['object_b'],lab)for q in b['queries']],u['objects'],u['dimension'])['consistent']is False
            cc.append(normalize([(q['object_a'],q['object_b'],lab)for q in b['queries']],u['objects'],u['dimension']))
        controls[key]=sum(sum(a[q]==b[q]for q in a)/len(a)for a,b in combinations(cc,2))/10
    for model in ref['models']:
        for dim in [1,2]:
            for n in range(3,13):
                group=groups[model,dim,n];assert len(group)==5 and len({r['s0_sha256']for r in group})==1
                for screen in ['all','strict','clean']:
                    valid=[r for r in group if r['graph_valid']and(screen=='all'or r[screen]is True)]
                    cs=[int(r['consistent'])for r in valid];aps=[]
                    for a,b in combinations(valid,2):
                        aa={tuple(k):v for k,v in a['canonical']};bb={tuple(k):v for k,v in b['canonical']}
                        assert aa.keys()==bb.keys()and a['s0_sha256']==b['s0_sha256']and a['order']!=b['order']
                        v=sum(aa[k]==bb[k]for k in aa)/len(aa);aps.append(v)
                        pairrows.append(dict(model=model,screen=screen,dim=dim,N=n,left=a['episode_id'],right=b['episode_id'],score=v))
                    for r in valid:branchrows.append(dict(model=model,screen=screen,dim=dim,N=n,episode=r['episode_id'],C_raw=int(r['consistent'])))
                    for metric,values in [('C_raw',cs),('A',aps)]:
                        points.append(dict(model=model,cohort=group[0]['cohort'],regime='greedy',screen=screen,dim=dim,N=n,metric=metric,
                            value=statistics.mean(values)if values else None,sample_sd=statistics.stdev(values)if len(values)>1 else None,
                            observed_score_count=len(values),n_retained=len(valid),m_planned=5,pairs_retained=len(aps),pairs_planned=10,
                            independent_S0_planned=1,pending_replacements=sum(r['pending']for r in group),
                            constant_label_A=controls[dim,n],sd_scope='trajectory outcomes'if metric=='C_raw'else'dependent pair scores; not SE or CI'))
    reference={(p['model'],p['screen'],p['dim'],p['N'],p['metric']):p for p in ref['points']if p['regime']=='greedy'}
    unchanged_checks=0
    for p in points:
        if p['N']not in [3,5]:
            before=reference[p['model'],p['screen'],p['dim'],p['N'],p['metric']]
            for field in ['value','sample_sd','n_retained','pairs_retained']:assert p[field]==before[field]
            unchanged_checks+=1
    judged=sum(r['repaired']and not r['pending']and r['status']=='complete'and r['strict']is not None for r in rows)
    complete_new=sum(r['repaired']and not r['pending']and r['status']=='complete'for r in rows)
    settled=sum(r['repaired']and not r['pending']and r['status']=='complete'and
                (r.get('judge_verdict_present')or r.get('judge_exhausted'))for r in rows)
    exhausted=sum(r.get('judge_exhausted',False)for r in rows)
    data=dict(models=ref['models'],styles=ref['styles'],regimes=['greedy'],screens=['all','strict','clean'],points=points,
        audit=dict(expected_replacements=168,collected_replacements=replaced,completed_new_trajectories=complete_new,fully_judged_new=judged,
                   judge_tasks_settled=settled,judge_failed_exhausted=exhausted,
                   pending_replacements=168-replaced,original_trajectories_reused=1232,unaffected_points_verified=unchanged_checks,
                   all_100_constant_controls_C_zero=True,SD_not_CI=True),
        status='FINAL'if replaced==168 and settled==complete_new else'INTERIM: pending repairs or judgment',
        changes='Only cyclic repairs at N3 all5 and N5 random01; original S0 retained. Query design is structurally conditioned, not the old iid orientation distribution.')
    state_digest=digest(data)
    if read(HERE/'render_digest.json',{}).get('digest')==state_digest:return data
    write(HERE/'RESULTS.json',data);csvout('POINTS_MEAN_SD.csv',points)
    if pairrows:csvout('DEPENDENT_PAIR_SCORES.csv',pairrows)
    if branchrows:csvout('RETAINED_BRANCH_SCORES.csv',branchrows)
    write(HERE/'MERGED_ROWS.json',rows)
    plot=(REFERENCE/'plot_sd.py').read_text()
    plot=plot.replace("HERE=Path(__file__).resolve().parent","HERE=Path(__file__).resolve().parent")
    plot=plot.replace("ax.plot(ns,ys,color=color", "\n        if a.metric=='A':ax.plot(ns,[r['constant_label_A']for r in pts],color='#ad7632',ls=':',lw=1.0,zorder=3)\n        ax.plot(ns,ys,color=color")
    plot=plot.replace("Bottom row: new models.","Selective cyclic repair at N=3 and N=5. Bottom row: new models.")
    plot=plot.replace("note=axes.flat[11];note.axis('off')", "note=axes.flat[11];note.axis('off')\n    control_note='\\nOrange: constant-label A\\non all 5 planned branches\\n(unfiltered design reference)' if a.metric=='A' else '\\nAll constant labels fail C'")
    plot=plot.replace("Missing scores stay gaps',transform=note.transAxes", "Missing scores stay gaps{control_note}',transform=note.transAxes")
    plot=plot.replace("No cross-S0 interval.","No cross-S0 interval. Pending repairs are excluded, never replaced by old scores.")
    (HERE/'plot_sd.py').write_text(plot)
    for screen in ['all','strict']:
        for dim in [1,2]:
            for metric in ['C_raw','A']:
                subprocess.run([str(ROOT/'.runtime/local-figures/bin/python'),str(HERE/'plot_sd.py'),'--regime','greedy','--screen',screen,'--dim',str(dim),'--metric',metric],check=True,stdout=subprocess.DEVNULL)
    sections=[]
    for dim in [2,1]:
        for screen in ['all','strict']:
            imgs=''.join(f'<a href="figures/{metric}_{screen}_greedy_{dim}d_sd_14models.pdf"><img src="figures/{metric}_{screen}_greedy_{dim}d_sd_14models.png" alt="{metric}"></a>'for metric in ['C_raw','A'])
            sections.append(f'<h2>{dim}D · Greedy · {screen.upper()}</h2><div class="pair">{imgs}</div>')
    html='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Greedy selective cyclic repair</title><style>body{font:16px/1.6 system-ui;margin:30px auto;max-width:1700px;padding:20px}img{width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:15px}@media(max-width:800px){.pair{grid-template-columns:1fr}}</style>'
    html+=f'<h1>Greedy：定向有环替换后的14模型曲线</h1><p><b>{data["status"]}</b> · 补跑终态 {replaced}/168 · 完整轨迹判分已结算 {settled}/{complete_new}（三项标签均明确 {judged} 条；有限失败 {exhausted} 条）。保留原1232条轨迹；待补跑槽位暂为空，不混用旧题结果。</p>'
    html+='<p>阴影为±1 SD，不是置信区间。橙色点线为当前题集恒定标签A负控，灰虚线为均匀标签参照。STRICT沿用MiMo三项均明确false，unknown不通过；每点仍只有一个原S0。</p><a href="POINTS_MEAN_SD.csv">逐点均值、SD、样本数</a>'+''.join(sections)
    (HERE/'index.html').write_text(html)
    write(HERE/'render_digest.json',dict(digest=state_digest,at=time.time()))
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cycle','watch','judge']);a=p.parse_args()
    if a.action=='judge':
        freeze_judge();executor.JUDGE=JUDGE;executor.judge_loop(time.time()+24*3600,3,0);return
    while True:
        try:
            n=collect();rows,count=repaired_rows();data=render(rows,count)
            write(HERE/'REFRESH_STATUS.json',dict(pid=os.getpid(),at=time.time(),new_sources=n,status=data['status'],audit=data['audit']))
            print(json.dumps(data['audit']),flush=True)
            if data['status']=='FINAL':return
        except Exception as e:
            write(HERE/'REFRESH_STATUS.json',dict(pid=os.getpid(),at=time.time(),state='needs_attention',error=repr(e)))
            if a.action=='cycle':raise
        if a.action=='cycle':return
        time.sleep(90)


if __name__=='__main__':main()
