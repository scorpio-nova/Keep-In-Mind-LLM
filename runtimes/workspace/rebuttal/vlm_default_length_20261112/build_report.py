"""Merge only audited continuations; missing executions never become zero scores."""
from pathlib import Path
import html
import importlib.util
import json
import statistics as st
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
DATA=PROJECT/'rebuttal/hidden_describe_full_20261110/data'
spec=importlib.util.spec_from_file_location('frozen_score',PROJECT/'rebuttal/hidden_full_20261109/score_full.py')
scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
MODELS=[('base8','Qwen3-VL-8B'),('base32','Qwen3-VL-32B'),('qwen27','Qwen3.8-27B'),
        ('gemma31','Gemma 4 31B'),('ministral14','Ministral 3 14B Instruct')]
ARM_MAP={'V':'G_V_image','H':'G_H_text_KV','R':'G_text_reset_matched'}

def main():
    cases=json.loads((DATA/'manifest.json').read_text())['cases']
    plan=json.loads((ROOT/'RETRY_PLAN.json').read_text());rows=[];summaries=[]
    for key,label in MODELS:
        fresh=ROOT/'remote/results'/key
        if key in ['base8','base32']:
            old=PROJECT/'rebuttal/hidden_describe_full_20261110/results'/key
        elif key=='qwen27':old=PROJECT/'rebuttal/vlm_hybrid_extension_20261111/remote/results/qwen27'
        else:old=None
        for c in cases:
            cid=c['case_id'];needs_new=cid in plan.get(key,{}).get('descriptions',[]) or old is None
            if needs_new:
                audit=fresh/(cid+('_primary_audit.json' if key in ['base8','base32'] else '_audit.json'))
                if not audit.exists() or json.loads(audit.read_text())['status']!='audit_passed':continue
                if key in ['gemma31','ministral14'] and json.loads(audit.read_text()).get('native_matched_schedule_max_abs_logits')!=0.:
                    continue
            truth=json.loads((DATA/c['ground_truth']).read_text())
            expected=[(o['color'],o['shape']) for o in sorted(truth['objects'],key=lambda o:o['pixel_coords'][0])]
            for arm in ['V','H','R']:
                filename=cid+'_'+(ARM_MAP[arm] if key in ['base8','base32'] else arm)+'.json'
                path=(fresh if needs_new else old)/filename
                if not path.exists():continue
                raw=json.loads(path.read_text())
                rows.append(dict(model=key,case_id=cid,n_objects=c['n_objects'],arm=arm,
                    source=str(path.relative_to(PROJECT)),continued_description=needs_new,
                    **scorer.score(raw['answer'],expected)))
        group=[r for r in rows if r['model']==key]
        index={(r['case_id'],r['arm']):r for r in group}
        ids=[c['case_id'] for c in cases if all((c['case_id'],a) in index for a in ['V','H','R'])]
        entry=dict(model=key,label=label,n=len(ids),planned=40,complete=len(ids)==40,arms={})
        for arm in ['V','H','R']:
            ar=[index[cid,arm] for cid in ids];values=[100*r['horizontal_type_pair_f1'] for r in ar]
            entry['arms'][arm]=dict(mean=st.mean(values) if values else None,
               sd=st.stdev(values) if len(values)>1 else None,valid=sum(r['valid_output'] for r in ar))
        diffs=[100*(index[cid,'H']['horizontal_type_pair_f1']-index[cid,'R']['horizontal_type_pair_f1']) for cid in ids]
        entry['paired_H_minus_R']=dict(mean=st.mean(diffs) if diffs else None,sd=st.stdev(diffs) if len(diffs)>1 else None)
        summaries.append(entry)
    capture=json.loads((ROOT/'remote/REMOTE_SNAPSHOT_MANIFEST.json').read_text())['captured_at']
    timestamp=datetime.fromtimestamp(capture,timezone.utc).isoformat()
    result=dict(snapshot_at_utc=timestamp,scope='Description-allowed V/H/R only; CVRR excluded; old untruncated cases reused, selected truncated descriptions continued without experimental caps.',
        reporting='Mean ±1 sample SD across scenes; partial execution counts explicitly shown; invalid generated JSON receives zero; missing executions unscored.',
        rows=rows,summaries=summaries)
    (ROOT/'MERGED_PRIMARY_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    def fmt(v):return '—' if v is None else f'{v:.2f}'
    trs=[]
    for s in summaries:
        cells=[html.escape(s['label']),f"{s['n']}/40"+('（完整）' if s['complete'] else '（进行中）')]
        cells += [fmt(s['arms'][a]['mean'])+' ± '+fmt(s['arms'][a]['sd'])+f"；有效 {s['arms'][a]['valid']}/{s['n']}" for a in ['V','H','R']]
        cells += [fmt(s['paired_H_minus_R']['mean'])+' ± '+fmt(s['paired_H_minus_R']['sd'])]
        trs.append('<tr>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>VLM 原生长度实验</title><style>
body{font:16px/1.7 system-ui;margin:36px;color:#213047;background:#f8fafc}table{border-collapse:collapse;background:white}th,td{padding:10px 14px;border:1px solid #dce3eb}th{background:#eaf0f6}.note{max-width:1050px}a{color:#1461aa}</style>
<h1>VLM：原生上下文长度对照</h1><p class="note">允许描述图片；保持 greedy。移除描述和回答的实验 token 上限，以 READY／EOS 或模型原生上下文容量结束。CVRR 已排除。原先正常结束的样本保留，被截断的描述定向续跑后重算同一场景的回答。</p>
<p class="note">下表为 V/H/R 主对照。± 为场景间 1 SD，不是置信区间。未完成的场景不计零分，暂时的分数不可作为完整模型对比。无效 JSON 计零分。Gemma 和 Ministral 使用官方 BF16 权重，Qwen 沿用原 float32。</p>
<table><thead><tr><th>模型</th><th>已审计场景</th><th>V：图像可读</th><th>H：保留状态</th><th>R：同 token 无图重算</th><th>配对 H−R（百分点）</th></tr></thead><tbody>'''+''.join(trs)+'''</tbody></table><p><a href="MERGED_PRIMARY_RESULTS.json">逐场景分数与来源</a> · <a href="RETRY_PLAN.json">固定补跑清单</a></p></html>'''
    page=page.replace('<h1>VLM：原生上下文长度对照</h1>',
       '<h1>VLM：原生上下文长度对照</h1><p>结果快照：'+timestamp+'；此页并非实时监控。</p>')
    cancellation=ROOT/'remote/DIAGNOSTICS_CANCELLATION.json'
    if cancellation.exists():
        record=json.loads(cancellation.read_text())
        if record.get('status')=='cancelled_by_user':
            page=page.replace('</body>', '')+'<p class="note">额外的 instruction-only / assistant-only 诊断已按用户要求整组停止（88 条计划补跑，0 条完成）；检查点及错误记录已保留，未完成项不计零分。上表 600 条 V/H/R 主实验不受影响。</p>'
    (ROOT/'index.html').write_text(page)
    print(json.dumps([dict(model=s['model'],n=s['n'],complete=s['complete']) for s in summaries]))

if __name__=='__main__':main()
