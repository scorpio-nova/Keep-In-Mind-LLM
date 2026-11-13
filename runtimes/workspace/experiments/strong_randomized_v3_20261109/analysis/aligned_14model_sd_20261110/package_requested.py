"""Deliver only the two requested 2D/greedy/STRICT aligned figures."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import zipfile
from pypdf import PdfReader,PdfWriter

HERE=Path(__file__).resolve().parent
STEMS=['C_raw_strict_greedy_2d_sd_14models','A_strict_greedy_2d_sd_14models']

def main():
    data=json.loads((HERE/'RESULTS.json').read_text())
    selected=[p for p in data['points'] if p['regime']=='greedy' and p['screen']=='strict' and p['dim']==2]
    assert len(selected)==280
    with (HERE/'REQUESTED_POINTS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    branches=list(csv.DictReader((HERE/'RETAINED_BRANCH_SCORES.csv').open()))
    pairs=list(csv.DictReader((HERE/'DEPENDENT_PAIR_SCORES.csv').open()))
    for p in selected:
        pool=branches if p['metric']=='C_raw' else pairs
        values=[float(r['C_raw'] if p['metric']=='C_raw' else r['score']) for r in pool
                if (r['model'],r['regime'],r['screen'],int(r['dim']),int(r['N']))==(p['model'],'greedy','strict',2,p['N'])]
        assert len(values)==p['observed_score_count']
        if values:assert abs(statistics.mean(values)-p['value'])<1e-12
        else:assert p['value'] is None
        if len(values)>=2:assert abs(statistics.stdev(values)-p['sample_sd'])<1e-12
        else:assert p['sample_sd'] is None
        assert p['pairs_retained']==p['n_retained']*(p['n_retained']-1)//2
        if p['model'] in ['nanbeige33','qwen122']:assert p['n_retained']==0 and p['value'] is None
    writer=PdfWriter()
    for stem in STEMS:
        reader=PdfReader(HERE/'figures'/f'{stem}.pdf');assert len(reader.pages)==1
        writer.add_page(reader.pages[0])
    with (HERE/'GREEDY_NO_LEAK_2D_C_A_14MODELS.pdf').open('wb') as f:writer.write(f)
    readme='''# 2D · Greedy · STRICT：原11模型＋底排新3模型

按用户给的两张图重绘，原11模型排列、颜色、marker、均值与SD均保留；原说明位置仍为第4排第3格。第5排从左到右新增Nanbeige4.3-33B、Llama3.3-70B、Qwen3.5-122B-A10B。

两个图分别是原始图自洽C、跨随机分支的规范化关系一致A。此处“无leak”严格沿用参考图STRICT：首轮泄露、后续泄露和修订三项都明确false；unknown不通过。不是仅去掉首轮leak，也不是clean。

- 曲线为均值，阴影/竖线为±一个样本标准差（ddof=1）；C按有效轨迹0/1结果，A按有效分支对的agreement分数计算。A分支对共享端点，不独立，SD只描述离散度，不是标准误或置信区间。
- 只有1个分数时均值可画但SD不定义；没有分数时保留空白。SD显示范围裁在[0,1]，原SD保留在CSV。灰虚线是未条件化uniform-label参考，不是STRICT筛选后的期望。
- traj.是有效且通过STRICT的轨迹/原计划5条；pairs是两端均有效且通过STRICT的分支对/原计划10对。失败、拒答、unknown不缩小计划分母。每个N每模型只有1个实际S0，不是跨S0统计区间。
- Nan和Qwen在该筛选下没有有效轨迹，底排对应面板保留0/5、0/10与“无可计算分数”，不是得分0。Llama底排每N为5/5、10/10，但只观察response；Nan/Qwen有可见thinking。

## 实验设置核对

两批20个单元的完整JSON（含英文初始化、对象、所有查询顺序/朝向/提示）逐字相等；共享greedy S0跨5分支/两采样档的策略相同。MiMo-v2.6-pro、judge_v38_1、temp0、max32768和提示SHA256相同（aa7326784175bdc93c9ab7374adf897b9987f7f8666460551f34d681db8f8454）。只合并对应2D/greedy/STRICT的数据。

图指标统一用原V3可恢复JSON图口径以匹配参考图，不把新三模型的严格格式口径混入旧图。**本次2D/greedy所需的新模型图有效性与严格格式口径相同**；两者仅Nan default另有2条记录差异，不影响本次两张图。先前严格格式报告、原图和判分完全保留。

可对齐的实验设计不表示运行环境或模型输入相同：每模型独立生成S0，旧/新批次推理后端、模板和context上限存在差异；thinking可见模型与response-only不能当内部隐私保证等价。此图用于同设计下的描述展示，不作模型规模、后端或泄露的因果归因。

## 导出与核验

- 两页矢量合订PDF：GREEDY_NO_LEAK_2D_C_A_14MODELS.pdf。
- 单图PNG（300dpi）、PDF、SVG位于figures/；index.html可离线查看。
- REQUESTED_POINTS.csv是本次280个均值/SD/分母记录；原始轨迹和依赖分支对分数分别在RETAINED_BRANCH_SCORES.csv、DEPENDENT_PAIR_SCORES.csv。
- 原2200封存轨迹已逐源哈希复核；旧2640指标值及参考图880个均值/SD值保持一致。新旧合计2800轨迹，本次未调用模型或judge API。
- 完整兼容性和来源见ALIGNMENT.json、VALIDATION_REQUESTED.json、SOURCE_HASHES.json。复算脚本随包保留，在原项目环境使用已有.runtime/local-figures/bin/python。
'''
    (HERE/'README_REQUESTED_ZH.md').write_text(readme)
    css='body{font:16px/1.65 system-ui;max-width:1400px;margin:30px auto;padding:0 20px;color:#20343f}img{display:block;width:100%;height:auto}a{color:#126b86}p{max-width:1100px}'
    page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>2D Greedy 无leak · 新模型底排</title><style>{css}</style><h1>2D · Greedy · STRICT：新模型在最下面一排</h1><p>STRICT：首轮/后续无泄露、无修订；unknown不通过。均值±1样本标准差，不是置信区间。traj.有效轨迹/计划5；pairs可比分支对/计划10。Nan/Qwen该筛选下无有效图，空白不等于得分0。</p><p><a href="GREEDY_NO_LEAK_2D_C_A_14MODELS.pdf">下载两页矢量PDF</a> · <a href="REQUESTED_POINTS.csv">逐点数值、SD和分母</a> · <a href="README_REQUESTED_ZH.md">口径与对齐说明</a></p>'
    for stem,label in zip(STEMS,['Self-consistency C','Cross-order agreement A']):
        page+=f'<h2>{label}</h2><a href="figures/{stem}.pdf">单图PDF</a> · <a href="figures/{stem}.svg">SVG</a><img src="figures/{stem}.png" alt="14模型2D Greedy STRICT {label}，最下面一排为新增模型">'
    (HERE/'index.html').write_text(page+'</html>')
    result=dict(status='passed',requested_settings=dict(dim=2,regime='greedy',screen='strict',metrics=['C_raw','A']),
        model_positions=dict(original11=list(range(11)),original_note=11,new3=[12,13,14]),
        requested_metric_points_recomputed=280,means_SD_checked_against_exported_scores=True,
        source_audit=data['audit'],visual_review='Both requested figures inspected; new3 occupy full bottom row; count rows/labels and footer separated',
        parser_compatible_with_reference=True,SD_is_not_CI=True)
    (HERE/'VALIDATION_REQUESTED.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    names=['export_old.py','build_data.py','plot_sd.py','package_requested.py','RESULTS.json','ALIGNMENT.json','SOURCE_HASHES.json',
           'OLD_SOURCE_RECORDS.json','REQUESTED_POINTS.csv','RETAINED_BRANCH_SCORES.csv','DEPENDENT_PAIR_SCORES.csv',
           'GREEDY_NO_LEAK_2D_C_A_14MODELS.pdf','README_REQUESTED_ZH.md','index.html','VALIDATION_REQUESTED.json']
    names += [f'figures/{stem}.{ext}' for stem in STEMS for ext in ['png','pdf','svg']]
    hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
    (HERE/'REQUESTED_FILES_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    archive=HERE/'GREEDY_NO_LEAK_2D_14MODELS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for n in names+['REQUESTED_FILES_SHA256.json']:z.write(HERE/n,'GREEDY_NO_LEAK_2D_14MODELS/'+n)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n,h in hashes.items():assert hashlib.sha256(z.read('GREEDY_NO_LEAK_2D_14MODELS/'+n)).hexdigest()==h
    receipt=dict(filename=archive.name,bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),entries=len(names)+1,all_zip_hashes_verified=True)
    (HERE/'PACKAGE_REQUESTED_SHA256.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
