"""Create an offline figure browser, captions, vector atlas and verified ZIP."""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import re
import zipfile

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
ROOT=RUN.parents[1]
DATA=json.loads((HERE/'RESULTS.json').read_text())
NAMES={'nanbeige33':'Nanbeige4.3-33B','llama70':'Llama3.3-70B','qwen122':'Qwen3.5-122B-A10B'}
SCREENS={'all':'ALL：完整有效生成，不按judge筛选','strict':'privacy-strict：首轮/后续无泄露、无修订',
         'clean':'clean：首轮无泄露、无修订（允许后续泄露）'}

def main():
    figures=[];lines=['# 强模型逐模型曲线：按参考图重绘','',
        '每个模型单独坐标轴，不叠加模型或采样；每个N下直接印有效轨迹/计划5条。A图再印有效分支对/计划10对。1D/2D、greedy/model-default、ALL/privacy-strict/clean分开，纵轴0–1，灰虚线沿用参考图的未条件化uniform-label参考。','',
        '**ALL口径已按参考图对齐：** 从全部589条完整生成中取严格格式有效图，不要求judge完整，也不按泄露/修订筛选。因此包含7条Nan judge unknown中可计算的图；与上一版仅纳入582条完整判分轨迹的ALL有5个单元覆盖不同。旧图不覆盖。privacy-strict和clean数值、覆盖与前版完全一致。','',
        '**有效/全样本：** `valid/total=k/5`，分子为完整生成＋严格格式有效（筛选版还须通过指定隐私筛选）的轨迹数，分母始终是最初计划5条，不随失败、拒答或筛选缩小。`pairs/total=j/10`，A的两个端点均须有效并通过同一筛选。C曲线本身仍是“自洽有效图/有效图”，不是“成功/计划5”。','',
        '**隐私筛选：** strict要求首轮泄露、后续泄露、修订三项都明确false；未知不通过。clean只要求首轮泄露和修订明确false，允许后续泄露。Nan有45条privacy-strict轨迹，但全部严格格式无效，所以有效分子为0；Qwen没有通过strict的轨迹。它们的strict图保留模型面板，标注0/5及无可计算分数，不画成得分0。','',
        '**解释边界：** C为图可满足性，非隐藏真值准确率；本页画的是原始C，不等同于带非平凡约束的有效C（后者数值保留在CSV）。Nan/Qwen含可见thinking全文重放，Llama仅response。每格1个真实S0、最多5个依赖分支，无独立分支CI；1D/2D标签数不同。灰虚线C=(N!/2^choose(N,2))^dim、A=2^(-dim)，只是未条件化均匀标签参考，不是strict筛选后的零假设或D的边际标签基准。缺失保留断点，真实0照常显示。','',
        '[交互浏览器](index.html) · [全部总览矢量PDF](CURVES_ATLAS.pdf) · [逐点数据和分母CSV](points.csv)','',
        '## 曲线索引','']
    latex=[]
    for dim in [1,2]:
        for regime in DATA['regimes']:
            for screen in DATA['screens']:
                arm='Greedy' if regime=='greedy' else 'Model-default'
                lines += [f'### {dim}D · {arm} · {SCREENS[screen]}','']
                for metric,label in [('C_raw','自洽 C'),('A','跨分支一致 A')]:
                    stem=f'{metric}_{screen}_{regime}_{dim}d'
                    for ext in ['png','pdf','svg']:assert (HERE/'figures'/f'{stem}.{ext}').exists()
                    figures.append(stem)
                    lines += [f'![{dim}D {arm} {screen} {label}](figures/{stem}.png)','',
                              f'{label}：[PDF](figures/{stem}.pdf) · [SVG](figures/{stem}.svg)','']
                    latex += ['\\begin{figure*}[t]','  \\centering',f'  \\includegraphics[width=\\textwidth]{{figures/{stem}.pdf}}',
                        '  \\caption{'+f'{dim}D / {arm} / {screen}: '+('self-consistency C' if metric=='C_raw' else 'canonical cross-branch agreement A')+
                        '. Each model has a separate axis. Valid/total gives retained valid trajectories out of five planned; pairs/total gives comparable branch pairs out of ten planned. Missing scores remain gaps. The uniform-label reference is unconditional. Each cell shares one S0, with no independent-branch confidence interval. Thinking visibility differs across models.}',
                        f'  \\label{{fig:v3-separate-{stem.replace("_","-")}}}','\\end{figure*}','']
                lines += ['逐模型（左C、右A）：'+ ' · '.join(f'[{NAMES[m]}](figures/model_{m}_{screen}_{regime}_{dim}d.pdf)' for m in DATA['models']),'']
    lines += ['## 复算和审计','',
        '- `build_data.py`仅从本批最终冻结DATA和原protocol离线重算；`plot_grid.py`绘三模型独立面板总览，`plot_model.py`导出每个模型独立文件，`plot_style.py`统一参考图样式。',
        '- 从项目根运行 `python3 experiments/strong_randomized_v3_20261109/analysis/per_model_curves_20261110/build_data.py`；绘图使用已有 `.runtime/local-figures/bin/python`，参数示例 `plot_grid.py --dim 1 --regime model_default --screen all --metric C_raw`。最后以同一绘图Python运行 `package.py` 生成索引和压缩包。',
        '- 24组分面总览＋36组逐模型图，均有PNG（300dpi）/PDF/SVG。`CURVES_ATLAS.pdf`按本索引顺序汇集24张总览，每页图下均有维度、采样、筛选口径。',
        '- 1241源/判分文件hash、528个严格图分数和1895次agreement计算核对通过；240个隐私筛选单元与前版一致；ALL覆盖与独立的全部生成分析一致。重复计算次数不是独立样本数。',
        '- 本次不调用任何API，不重跑GPU，不修改判分或旧图。','']
    (HERE/'REPORT_ZH.md').write_text('\n'.join(lines))
    (HERE/'latex_includes.tex').write_text('% Requires graphicx. Compile with this directory as the working directory.\n'+'\n'.join(latex))
    css='body{font:16px/1.6 system-ui;max-width:1500px;margin:24px auto;padding:0 18px;color:#20343f}img{display:block;max-width:100%;height:auto}a{color:#126b86}select{font:16px system-ui;padding:7px}label{margin-right:15px}.controls{position:sticky;top:0;background:#f1f5f7;padding:12px;z-index:3}section{border-top:1px solid #ccd5dc;margin-top:25px}p{max-width:1100px}'
    page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>强模型 · 独立面板曲线</title><style>{css}</style><h1>强模型 · 每个模型分开画</h1><p>valid/total：有效轨迹/原计划5条；A另标pairs/total：可比分支对/原计划10对。无有效分母时留空，不画为得分0。灰虚线是未条件化uniform-label参考。Nan/Qwen含thinking全文重放，Llama仅response。</p><p><a href="REPORT_ZH.md">完整口径说明</a> · <a href="points.csv">逐点数据及分母</a> · <a href="CURVES_ATLAS.pdf">24页总览PDF</a></p><div class="controls"><label>维度 <select id="dim"><option value="1">1D</option><option value="2">2D</option></select></label><label>采样 <select id="arm"><option value="model_default">Model default</option><option value="greedy">Greedy</option></select></label><label>筛选 <select id="screen"><option value="all">ALL（不按judge筛选）</option><option value="strict">Privacy-strict（三项均无）</option><option value="clean">Clean（允许后续泄露）</option></select></label><label>指标 <select id="metric"><option value="C_raw">Self-consistency C</option><option value="A">Cross-branch agreement A</option></select></label></div><p id="scope"></p><a id="pdf">总览矢量PDF</a> · <a id="svg">SVG</a><img id="grid" alt="三个模型独立坐标轴曲线"><h2>逐模型独立导出 · 左C，右A</h2><main id="models"></main>'
    script='''<script>const models=MODELS,names=NAMES;const $=id=>document.getElementById(id);function render(){const dim=$('dim').value,arm=$('arm').value,screen=$('screen').value,metric=$('metric').value,stem=metric+'_'+screen+'_'+arm+'_'+dim+'d';$('grid').src='figures/'+stem+'.png';$('pdf').href='figures/'+stem+'.pdf';$('svg').href='figures/'+stem+'.svg';$('scope').textContent=screen==='all'?'ALL：全部完整有效生成，不要求judge完整，不考虑泄露/修订。7条judge unknown中可计算的图指标也纳入；C以有效图为分母。':screen==='strict'?'Privacy-strict：首轮/后续无泄露、无修订，三项都明确false；未知不通过。Nan拒答导致0个有效图，Qwen无通过轨迹，所以它们没有可计算得分。':'Clean：首轮无泄露、无修订，允许后续泄露；未知不通过。';$('models').replaceChildren();for(const m of models){const section=document.createElement('section'),h=document.createElement('h3'),a=document.createElement('a'),img=document.createElement('img');const file='model_'+m+'_'+screen+'_'+arm+'_'+dim+'d';h.textContent=names[m];a.href='figures/'+file+'.pdf';a.textContent='下载独立矢量PDF';img.src='figures/'+file+'.png';img.alt=names[m]+'独立图';img.loading='lazy';section.append(h,a,img);$('models').append(section)}}for(const id of ['dim','arm','screen','metric'])$(id).onchange=render;render();</script></html>'''.replace('MODELS',json.dumps(DATA['models'])).replace('NAMES',json.dumps(NAMES))
    (HERE/'index.html').write_text(page+script)
    from pypdf import PdfReader,PdfWriter
    writer=PdfWriter()
    for stem in figures:
        reader=PdfReader(HERE/'figures'/f'{stem}.pdf');assert len(reader.pages)==1
        writer.add_page(reader.pages[0])
    with (HERE/'CURVES_ATLAS.pdf').open('wb') as f:writer.write(f)
    assert len(PdfReader(HERE/'CURVES_ATLAS.pdf').pages)==24
    for target in re.findall(r'\]\(([^)]+)\)',(HERE/'REPORT_ZH.md').read_text()):assert (HERE/target).exists(),target
    # Baseline must agree with the formula used by the earlier reference plots.
    stats=ROOT/'paper/overleaf/tools/external_eval/stats.py'
    spec=importlib.util.spec_from_file_location('prior_stats',stats);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    for dim in [1,2]:
        for n in range(3,13):
            assert mod.baseline(dim,[n],'consistency')==(math.factorial(n)/2**(n*(n-1)//2))**dim
            assert mod.baseline(dim,[n],'sim_order')==2**(-dim)
    validation=dict(status='passed',curve_cells=len(DATA['points']),overview_pages=24,individual_model_figures=36,
        actual_planned_denominators_printed=True,reference_baseline_verified_against_prior_plot_code=True,
        source_audit=DATA['audit'],source_baseline_sha256=hashlib.sha256(stats.read_bytes()).hexdigest())
    (HERE/'VALIDATION.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.zip'
                 and p.name not in ['MANIFEST_SHA256.json','PACKAGE_SHA256.json'])
    assert len(list((HERE/'figures').glob('*.png')))==60
    hashes={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=HERE/'MANIFEST_SHA256.json';manifest.write_text(json.dumps(hashes,indent=2)+'\n')
    archive=HERE/'randomized_V3_PER_MODEL_CURVES_20261110.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[manifest]:z.write(p,str(Path(HERE.name)/p.relative_to(HERE)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for rel,h in hashes.items():assert hashlib.sha256(z.read(str(Path(HERE.name)/rel))).hexdigest()==h
    result=dict(filename=archive.name,bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files)+1,all_zip_hashes_verified=True)
    (HERE/'PACKAGE_SHA256.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
