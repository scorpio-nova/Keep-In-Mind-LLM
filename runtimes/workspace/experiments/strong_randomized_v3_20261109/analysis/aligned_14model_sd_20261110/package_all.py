"""Export the requested unfiltered 2D Greedy C/A with means, SD and support."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import zipfile
from pypdf import PdfReader,PdfWriter

HERE=Path(__file__).resolve().parent
STEMS=['C_raw_all_greedy_2d_sd_14models','A_all_greedy_2d_sd_14models']

def main():
    data=json.loads((HERE/'RESULTS.json').read_text())
    selected=[p for p in data['points'] if (p['regime'],p['screen'],p['dim'])==('greedy','all',2)]
    assert len(selected)==280
    with (HERE/'ALL_GREEDY_2D_POINTS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    branches=list(csv.DictReader((HERE/'RETAINED_BRANCH_SCORES.csv').open()))
    pairs=list(csv.DictReader((HERE/'DEPENDENT_PAIR_SCORES.csv').open()))
    for p in selected:
        pool=branches if p['metric']=='C_raw' else pairs
        values=[float(r['C_raw'] if p['metric']=='C_raw' else r['score']) for r in pool
                if (r['model'],r['regime'],r['screen'],int(r['dim']),int(r['N']))==(p['model'],'greedy','all',2,p['N'])]
        assert len(values)==p['observed_score_count']
        if values:assert abs(statistics.mean(values)-p['value'])<1e-12
        else:assert p['value'] is None
        if len(values)>=2:assert abs(statistics.stdev(values)-p['sample_sd'])<1e-12
        else:assert p['sample_sd'] is None
        assert p['m_planned']==5 and p['pairs_planned']==10
        assert p['pairs_retained']==p['n_retained']*(p['n_retained']-1)//2
    support=[]
    for m in data['models']:
        group=[r for r in selected if r['model']==m and r['metric']=='C_raw']
        support.append(dict(model=m,valid=sum(r['n_retained'] for r in group),planned=50,
                            pairs=sum(r['pairs_retained'] for r in group),pairs_planned=100))
    # Compare coverage with the independently generated per-model ALL export.
    prior=json.loads((HERE.parent/'per_model_curves_20261110/RESULTS.json').read_text())
    for s in support[-3:]:
        points=[r for r in prior['points'] if (r['model'],r['regime'],r['screen'],r['dim'])==(s['model'],'greedy','all',2)]
        assert s['valid']==sum(r['valid'] for r in points)
        assert s['pairs']==sum(r['A_pairs'] for r in points)
    writer=PdfWriter()
    for stem in STEMS:
        reader=PdfReader(HERE/'figures'/f'{stem}.pdf');assert len(reader.pages)==1
        writer.add_page(reader.pages[0])
    with (HERE/'GREEDY_ALL_2D_C_A_14MODELS.pdf').open('wb') as f:writer.write(f)
    report='''# 2D · Greedy · ALL：不按leak/judge筛选

与上一版STRICT两图保持相同14模型顺序、位置、颜色、坐标、样本数标注和均值±1样本标准差画法。新增Nanbeige4.3-33B、Llama3.3-70B、Qwen3.5-122B-A10B仍在最下面整排。

**ALL不要求无泄露，不排除修订，不要求judge成功或完整。** 只要求生成完整、按原V3可恢复JSON图口径有效。7条新批Nan judge unknown中可计算的完整有效图照常纳入。失败、未完成和无效图没有C/A得分，仍保留在原计划分母。

- C：一致有效图数/有效轨迹数；A：同一真实S0的不同有效分支间规范化关系一致率均值。C不是隐藏真值准确率，也不是端到端成功/计划轨迹。
- traj.是有效轨迹/原计划5；pairs是可比分支对/原计划10。有效性分母没有因泄露、修订或judge unknown而减少。
- 阴影/竖线为±1样本标准差（ddof=1）：C使用轨迹0/1结果，A使用依赖分支对agreement分数。不是置信区间或标准误；不足2个分数时SD不定义，均值可画；缺失保留空白。
- 灰虚线沿用未条件化uniform-label参考，显示SD裁在[0,1]。每模型每N只有1个真实S0，分支及其pair不独立。
- 原11模型来自封存V3批次，新3模型20单元完整JSON与旧批逐字相同。两批后台、模型模板/context与可见thinking设置仍有差异；合图是同设计下描述展示，不作因果排名。新3模型的2D/greedy原V3有效图与严格格式有效图相同。

## 本次文件

- GREEDY_ALL_2D_C_A_14MODELS.pdf：C、A两页矢量合订版。
- figures/C_raw_all_greedy_2d_sd_14models.*：C的PNG/PDF/SVG；A_all_greedy_2d_sd_14models.*：A的PNG/PDF/SVG。
- ALL_GREEDY_2D_POINTS.csv：280个逐点均值、SD、分母；原轨迹C和依赖pair分数另存对应CSV。
- all_index.html：离线浏览；VALIDATION_ALL_GREEDY_2D.json：逐点复算与覆盖；ALL_FILES_SHA256.json：包内哈希。

旧STRICT图和旧ZIP未覆盖。本次只离线绘图，没有模型或judge API调用。
'''
    (HERE/'README_ALL_GREEDY_2D_ZH.md').write_text(report)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>2D Greedy ALL · 14模型</title><style>body{font:16px/1.65 system-ui;max-width:1400px;margin:30px auto;padding:0 20px;color:#20343f}img{width:100%;height:auto}a{color:#126b86}</style><h1>2D · Greedy · ALL：不按泄露/修订/judge筛选</h1><p>全部完整且图有效轨迹。新增3模型仍在最下面一排；均值±1样本标准差（不是CI）。traj.有效轨迹/计划5，pairs可比分支对/计划10。</p><p><a href="GREEDY_ALL_2D_C_A_14MODELS.pdf">两页矢量PDF</a> · <a href="ALL_GREEDY_2D_POINTS.csv">逐点数值及分母</a> · <a href="README_ALL_GREEDY_2D_ZH.md">口径说明</a> · <a href="index.html">之前STRICT版</a></p>'''
    for stem,label in zip(STEMS,['Self-consistency C','Cross-order agreement A']):
        page+=f'<h2>{label}</h2><a href="figures/{stem}.pdf">PDF</a> · <a href="figures/{stem}.svg">SVG</a><img src="figures/{stem}.png" alt="2D Greedy ALL {label}">'
    (HERE/'all_index.html').write_text(page+'</html>')
    result=dict(status='passed',settings=dict(dim=2,regime='greedy',screen='all'),points_verified=280,
                means_SD_recomputed_from_exported_scores=True,model_positions=dict(original11=list(range(11)),note=11,new3=[12,13,14]),
                coverage=support,uses_privacy_filter=False,requires_judge_verdict=False,SD_not_CI=True,source_audit=data['audit'])
    (HERE/'VALIDATION_ALL_GREEDY_2D.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    names=['package_all.py','plot_sd.py','build_data.py','export_old.py','RESULTS.json','ALIGNMENT.json','SOURCE_HASHES.json','OLD_SOURCE_RECORDS.json',
           'ALL_GREEDY_2D_POINTS.csv','RETAINED_BRANCH_SCORES.csv','DEPENDENT_PAIR_SCORES.csv','GREEDY_ALL_2D_C_A_14MODELS.pdf',
           'README_ALL_GREEDY_2D_ZH.md','all_index.html','VALIDATION_ALL_GREEDY_2D.json']
    names += [f'figures/{stem}.{ext}' for stem in STEMS for ext in ['png','pdf','svg']]
    hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
    (HERE/'ALL_FILES_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    archive=HERE/'GREEDY_ALL_2D_14MODELS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for n in names+['ALL_FILES_SHA256.json']:z.write(HERE/n,'GREEDY_ALL_2D_14MODELS/'+n)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n,h in hashes.items():assert hashlib.sha256(z.read('GREEDY_ALL_2D_14MODELS/'+n)).hexdigest()==h
    receipt=dict(filename=archive.name,bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),entries=len(names)+1,all_zip_hashes_verified=True)
    (HERE/'PACKAGE_ALL_SHA256.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
