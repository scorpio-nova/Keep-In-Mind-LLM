"""Create captions/index and verify the small curve export archive."""
from pathlib import Path
import hashlib
import json
import zipfile

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'plot_data.json').read_text())
SCREENS={'all':'未按隐私筛选（仅完整判分轨迹）','clean':'clean（首轮无泄露且无修订，允许后续泄露）',
         'strict':'privacy-strict（首轮/后续均无泄露、无修订）'}
REGIMES={'greedy':'Greedy','model_default':'Model-default'}

def main():
    lines=['# randomized V3：与前几批对应的逐N曲线','',
        '使用三模型最终冻结结果，横轴 N=3–12，区分1D/2D及greedy/default。仿照前几批new_task_by_n曲线保留 C、有效C、A 及 all/clean/strict 三口径；新增每页三指标总览。旧批次与本批的初始化、分支数、判分/格式等协议不同，**此处只复用图式，不拼接旧数据或声明跨批次排名**。','',
        '## 读图口径','',
        '- C：严格格式有效图中的可满足图比例；有效C：再满足非平凡约束。它们都是以有效图为条件的比例，不是按全部计划轨迹计的端到端成功率。',
        '- A：同一S0的有效分支间、朝向规范化后的关系一致率。每个N/维度/模型只有1个S0、5分支、最多10分支对；不作独立分支CI。',
        '- 实心点表示该点5个有效分支（C）或10个可比分支对（A），空心点表示部分覆盖。缺失不填0，折线在缺失处断开；真实0照常画出。',
        '- 所有主图先要求完整生成且完整judge。7条Nan judge unknown均不进入主曲线，也不通过clean/strict；全生成口径的图产出另见上一份分析报告。无隐私筛选不等于纳入未判轨迹。',
        '- Nan/Qwen含可见thinking全文重放；Llama仅response。图例明确通道差异。不同曲线有效图及筛选覆盖不同，不能直接作总体模型排名。',
        '- strict图中Nan和Qwen没有有效图可计算C/A，只有Llama曲线；这表示无有效分母，不代表两模型C/A测得0。Nan共有45条strict轨迹，但全部拒答导致严格格式无效。',
        '- 1D与2D的关系标签数不同，原始A基准不同。连线仅连接已观测N值，不表示插值成立、单调性或扩展规律。','',
        '## 曲线总览','']
    latex=[]
    for regime in data['regimes']:
        for screen in data['screens']:
            stem=f'{regime}_{screen}'
            caption=f'{REGIMES[regime]}；{SCREENS[screen]}。上排1D、下排2D，三列依次C、有效C、A。有效图/分支对逐点分母见配套coverage及points.csv。'
            lines += [f'### {REGIMES[regime]} · {SCREENS[screen]}','',
                      f'![{caption}](figures/{stem}_curves.png)','',caption,'',
                      f'[总览PDF](figures/{stem}_curves.pdf) · [SVG](figures/{stem}_curves.svg) · [覆盖图](figures/{stem}_coverage.png)','',
                      '单指标大图：'+ ' · '.join(f'[{label} PNG](figures/{stem}_{metric}.png) / [PDF](figures/{stem}_{metric}.pdf)' for metric,label in [('C_raw','C'),('C_effective','有效C'),('A','A')]),'']
            latex += ['\\begin{figure*}[t]','  \\centering',f'  \\includegraphics[width=\\textwidth]{{figures/{stem}_curves.pdf}}',
                '  \\caption{'+f'{REGIMES[regime]} / {screen}: strict-format self-consistency, effective consistency and branch agreement versus N. Rows show 1D/2D. Filled points have 5 valid trajectories or 10 branch pairs; hollow points have partial support. Missing scores remain blank. One shared S0 per cell; no inferential CI. Thinking visibility and conditional denominators differ across models.'+'}',
                f'  \\label{{fig:v3-{stem.replace("_","-")}}}','\\end{figure*}','']
    lines += ['## 文件、复算与审计','',
        '- `points.csv` / `plot_data.json`：360个逐点记录，逐项保留planned、生成完整、judge完整/unknown、筛选通过、有效图、C分子/分母和A分支对数。',
        '- `build_data.py`：从最终DATA和原冻结protocol重算曲线，验证1241源/判分哈希，1875次agreement计算（含筛选间重叠，不是独立样本数），并逐点对照最终快照的未筛选主表。',
        '- `plot_curves.py --regime greedy --screen all`：总览；加 `--metric C_raw`、`C_effective` 或 `A` 导出单指标大图。',
        '- `plot_coverage.py --regime greedy --screen all`：对应分母图。绘图用项目现有 `.runtime/local-figures/bin/python`。',
        '- `latex_includes.tex`：论文导入片段；`MANIFEST_SHA256.json`：文件哈希。30张图均有PNG（300dpi）/PDF/SVG，共90个图文件。',
        '- [完整结果解释](../interpretation_20261110/RESULTS_ANALYSIS_ZH.md)。本次只离线读数据，没有新API或GPU实验。','']
    (HERE/'CURVES_ZH.md').write_text('\n'.join(lines))
    (HERE/'latex_includes.tex').write_text('% Requires graphicx. Compile with this folder as the working directory.\n'+'\n'.join(latex))
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.zip'
                 and p.name not in ['MANIFEST_SHA256.json','PACKAGE_SHA256.json'])
    assert len(list((HERE/'figures').glob('*.png')))==30
    hashes={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=HERE/'MANIFEST_SHA256.json'
    manifest.write_text(json.dumps(dict(input_DATA_sha256=data['input_DATA_sha256'],files=hashes,audit=data['audit']),indent=2)+'\n')
    archive=HERE/'randomized_V3_N_CURVES_20261110.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[manifest]:z.write(p,str(Path(HERE.name)/p.relative_to(HERE)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for rel,h in hashes.items():assert hashlib.sha256(z.read(str(Path(HERE.name)/rel))).hexdigest()==h
    result=dict(filename=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,
                files=len(files)+1,all_zip_file_hashes_verified=True)
    (HERE/'PACKAGE_SHA256.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
