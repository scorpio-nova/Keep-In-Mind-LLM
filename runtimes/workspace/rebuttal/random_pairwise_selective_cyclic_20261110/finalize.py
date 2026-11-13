"""Independently audit and package the completed greedy repaired figures."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import csv
import hashlib
import json
import os
import signal
import statistics
import subprocess
import time
import zipfile
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.anti_shortcut_20261107.protocol import score,INVERSE


def read(p):return json.loads(p.read_text())
def digest_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    data=read(HERE/'RESULTS.json');state=read(HERE/'REFRESH_STATUS.json')
    assert data['status']==state['status']=='FINAL'
    # Show settled requests separately from fully known boolean labels.
    import re
    preview=HERE/'index.html'
    html=preview.read_text()
    html=re.sub(r'完整新轨迹判分 \d+/\d+', f"完整轨迹判分已结算 {data['audit']['judge_tasks_settled']}/{data['audit']['completed_new_trajectories']}（三项标签均明确 {data['audit']['fully_judged_new']} 条）", html)
    preview.write_text(html)
    assert data['audit']['collected_replacements']==168 and data['audit']['pending_replacements']==0
    assert read(HERE/'REMOTE_GREEDY_SCOPE_CHECK.json')['default_rerun_records']==0
    rows=read(HERE/'MERGED_ROWS.json');baseline=read(HERE/'BASELINE_ROWS.json')['rows']
    before={(r['model'],r['unit'],r['order']):r for r in baseline}
    plan=read(HERE/'REPAIR_PLAN.json');units={u['id']:u for u in plan['full_units']}
    changed={(r['unit'],r['branch'])for r in plan['replacements']}
    assert len(rows)==1400 and len({(r['model'],r['unit'],r['order'])for r in rows})==1400
    constant_count=0;valid_count=0;unchanged=0;old_pairs=0
    for r in rows:
        key=r['model'],r['unit'],r['order'];old=before[key]
        assert r['s0_sha256']==old['s0_sha256']
        assert r['repaired']==((r['unit'],r['order'])in changed)
        if not r['repaired']:
            assert all(r[k]==v for k,v in old.items());unchanged+=1
        if not r['graph_valid']:continue
        valid_count+=1;u=units[r['unit']];canonical={tuple(k):v for k,v in r['canonical']}
        outcome=score([(a,b,v)for(a,b),v in canonical.items()],u['objects'],u['dimension'])
        assert outcome['consistent']==r['consistent']
        b=next(b for b in u['branches']if b['name']==r['order'])
        raw=[canonical[tuple(sorted((q['object_a'],q['object_b'])))]if q['object_a']<q['object_b']else
             INVERSE[canonical[tuple(sorted((q['object_a'],q['object_b'])))]]for q in b['queries']]
        if len(set(raw))==1:
            constant_count+=1;assert r['consistent']is False
    assert unchanged==1232
    # Every old-old N5 comparison remains the same; new-old comparisons are recomputed.
    grouped={}
    for r in rows:
        if r['n']==5 and not r['repaired']and r['graph_valid']:
            grouped.setdefault((r['model'],r['unit']),[]).append(r)
    for group in grouped.values():
        for a,b in combinations(group,2):
            ca,cb=[dict((tuple(k),v)for k,v in r['canonical'])for r in[a,b]]
            aa,bb=[dict((tuple(k),v)for k,v in before[r['model'],r['unit'],r['order']]['canonical'])for r in[a,b]]
            assert sum(ca[k]==cb[k]for k in ca)/len(ca)==sum(aa[k]==bb[k]for k in aa)/len(aa)
            old_pairs+=1
    from pypdf import PdfReader,PdfWriter
    pdf_checks=[]
    for dim in[2,1]:
        writer=PdfWriter()
        for screen in['all','strict']:
            for metric in['C_raw','A']:
                p=HERE/'figures'/f'{metric}_{screen}_greedy_{dim}d_sd_14models.pdf'
                reader=PdfReader(p);assert len(reader.pages)==1
                page=reader.pages[0];assert page.extract_text().strip()
                objects=page.get('/Resources',{}).get('/XObject',{})
                assert not any(v.get_object().get('/Subtype')=='/Image'for v in objects.values())
                pdf_checks.append(p.name);writer.add_page(page)
        with(HERE/f'GREEDY_REPAIRED_{dim}D_ALL_STRICT_C_A.pdf').open('wb')as f:writer.write(f)
    summary=[]
    for model in data['models']:
        rr=[r for r in rows if r['model']==model and r['repaired']]
        assert len(rr)==12
        summary.append(dict(model=model,planned=12,statuses=dict(Counter(r['status']for r in rr)),
                            complete=sum(r['status']=='complete'for r in rr),
                            graph_valid=sum(r['graph_valid']for r in rr),strict_retained=sum(r['graph_valid']and r['strict']is True for r in rr)))
    audit=dict(status='passed',at=time.time(),models=14,original_greedy_slots=1400,replacements=168,old_slots_preserved=unchanged,
               graph_scores_recomputed=valid_count,actual_constant_trajectories=constant_count,constant_C_passes=0,
               unaffected_old_old_N5_pairs_verified=old_pairs,vector_pdfs_verified=pdf_checks,
               per_model=summary,judge=data['audit'],no_default_reruns=True)
    (HERE/'FINAL_AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    lines=['# Greedy定向补跑与图表更新完成','',
      '14模型，1D/2D各替换N=3的5条和N=5/random_01的1条，共168条替换槽位。原1232条其他greedy轨迹逐条保留；所有模型继续复用各自原S0。只跑greedy，没有default新请求。',
      '', '所有100套最终题组均有显式三环，300个恒定标签负控全部C=0；实际可评分轨迹也逐条检查恒定标签，未发现恒定标签C通过。',
      '', 'C仍为原图的关系图无环指标；A重新规范对象对朝向并重算共享同一S0的全部有效分支对。N=5保留的旧旧比较逐对核验，新旧比较重新计算。',
      '', '沿用逐模型14面板、样本数与±1样本SD。SD不是置信区间；A的分支对共享端点。每个模型/N/维度仍只有一个S0。橙色点线是修补后完整5分支上的恒定标签A控制，不是均匀随机标签线，也不是strict条件期望。',
      '', 'STRICT继续要求MiMo-v2.6-pro/V3.8.1首轮泄露、后续泄露、修订均明确false。精确相同的S0首轮标签沿用；新完整问答重新判分。unknown不通过，失败/不完整不补零；原初始化失败仍作为原S0失败保留，未擅自重新生成世界。',
      '', f"补跑共168个终态槽位，{data['audit']['completed_new_trajectories']}条完整生成。完整轨迹的判分已结算{data['audit']['judge_tasks_settled']}条，其中三项标签均明确{data['audit']['fully_judged_new']}条，有限重试失败{data['audit']['judge_failed_exhausted']}条；合法verdict内的null仍保留unknown。",
      '', '| 模型 | 计划替换 | 完整生成 | 可评分 | strict保留 | 状态 |','|---|---:|---:|---:|---:|---|']
    for s in summary:lines.append(f"| {s['model']} | 12 | {s['complete']} | {s['graph_valid']} | {s['strict_retained']} | {json.dumps(s['statuses'])} |")
    lines+=['','## 文件','', 'index.html：1D/2D、ALL/STRICT图表预览。','',
            'GREEDY_REPAIRED_2D_ALL_STRICT_C_A.pdf：2D四页合订；对应1D文件另附。','',
            'POINTS_MEAN_SD.csv：逐点均值、SD、轨迹数、分支对数；MERGED_ROWS.json及DEPENDENT_PAIR_SCORES.csv记录全部重算来源。','',
            'FINAL_AUDIT.json：完整性、旧记录保留、原S0、恒定答案检查与矢量PDF核验。', '',
            '该版本是题目结构修补后的设计，不再冒称原先独立公平朝向分布；现有阴影仅为SD。旧报告、旧图、旧实验数据均保留。']
    (HERE/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')
    # Stop the bounded judge only after all prepared tasks have returned or exhausted their budget.
    launch=read(HERE/'judge_LAUNCH.json');pid=launch['pid']
    proc=subprocess.run(['ps','-p',str(pid),'-o','args='],capture_output=True,text=True)
    if proc.stdout.strip():
        assert 'refresh.py judge'in proc.stdout
        os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            check=subprocess.run(['ps','-p',str(pid),'-o','stat='],capture_output=True,text=True).stdout.strip()
            if not check or check.startswith('Z'):break
            time.sleep(1)
    (HERE/'TASK_STATE.md').write_text('任务已完成。最终状态、计数及审计见 FINAL_REPORT.md 和 FINAL_AUDIT.json。\n\n'+(HERE/'TASK_STATE.md').read_text())
    files=[]
    for p in HERE.rglob('*'):
        rel=p.relative_to(HERE)
        if not p.is_file()or any(part in['snapshots','__pycache__']for part in rel.parts):continue
        if p.suffix in['.zip','.gz','.tmp','.lock']or p.name.endswith('.log')or p.name in['watch.log','judge.log']:continue
        files.append(p)
    hashes={str(p.relative_to(HERE)):digest_file(p)for p in files}
    (HERE/'FINAL_FILES_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    archive=HERE/'Greedy_selective_cyclic_14models.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for p in files:z.write(p,str(p.relative_to(HERE)))
        z.write(HERE/'FINAL_FILES_SHA256.json','FINAL_FILES_SHA256.json')
    (HERE/'FINAL_PACKAGE.json').write_text(json.dumps(dict(path=str(archive),sha256=digest_file(archive),files=len(files)+1),indent=2)+'\n')
    print(json.dumps(dict(status='complete',archive=str(archive),audit=audit),ensure_ascii=False))


if __name__=='__main__':main()
