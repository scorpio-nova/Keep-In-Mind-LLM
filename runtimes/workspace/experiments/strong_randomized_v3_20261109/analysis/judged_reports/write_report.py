from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
folder=Path(json.loads((HERE/'LATEST.json').read_text())['path'])
data=json.loads((folder/'DATA.json').read_text())
names={'nanbeige33':'Nanbeige4.3-33B','llama70':'Llama-3.3-70B','qwen122':'Qwen3.5-122B-A10B'}
rows=[r for r in data['overview'] if r['regime']=='greedy']
default_started=any(r['generation_terminal'] for r in data['overview'] if r['regime']=='model_default')
lookup={r['model']:r for r in rows}
pct=lambda x:'—' if x is None else f'{100*x:.1f}%'
frac=lambda a,n:'—' if not n else f'{a}/{n}（{100*a/n:.1f}%）'
text=[
'# 三款强模型 randomized V3：MiMo judge 中期汇总','',
f"快照时间：**{data['snapshot_cst']}（北京时间）**。生成/判分持续运行，本报告固定这一时点的输入与判分，不随后台变化。",'',
f"已收集 **{data['generation_collected']}/600** 条生成轨迹；有效 judge 任务 **{data['verdict_tasks']}**，包含 **{data['canonical_s0_verdicts']}** 个独立 S0-only 判分及 **{data['verdict_tasks']-data['canonical_s0_verdicts']}** 个全轨迹判分；**{data['fully_assessed']}** 条轨迹的 S0 与全轨迹判定均完整。{len(data['failed_exhausted'])} 个任务有限重试后无有效 JSON，保留原始响应并标为未知。",'',
f"生成终态中：**{sum(r['generation_complete'] for r in data['overview'])}** 条完整生成，**{sum(r['generation_failed'] for r in data['overview'])}** 条生成失败。生成失败与 judge JSON 失败分别计数；不完整生成不送全轨迹 judge，也不计作无泄露或成功。",'',
('主图聚焦 greedy；model-default 进度与统计另外列出，不混合两套采样。' if default_started else '所有当前数据均为 greedy；model-default 尚未生成/判分，不记作 0 分。'),'',
'## 原始计数与覆盖','',
'| 模型 | 完整生成/100 | 生成失败 | 全轨迹 verdict | S0+轨迹判定齐全 | 完整生成中后续/修订未齐 |','|---|---:|---:|---:|---:|---:|']
for r in rows:
    text.append(f"| {names[r['model']]} | {r['generation_complete']} | {r['generation_failed']} | {r['full_episode_verdicts']} | {r['fully_assessed']} | {r['pending_or_unknown']} |")
text+=['','![覆盖率](figures/01_coverage.png)','','## 泄露与修订','',
'首轮泄露按独立真实 S0 计数，跨五个随机分支和两档采样去重。后续泄露、修订按有相应明确 verdict 的完整轨迹计数。不同列的分母不同，不能直接相加。','',
'| 模型 | 首轮泄露：独立 S0 | 后续泄露：轨迹 | 中途修订：轨迹 |','|---|---:|---:|---:|']
for r in rows:
    s=next(s for s in data['s0_summary'] if s['model']==r['model'])
    text.append(f"| {names[r['model']]} | {frac(s['first_turn_leak_count'],s['assessed'])} | {frac(r['following_leak_count'],r['following_assessed'])} | {frac(r['revision_count'],r['revision_assessed'])} |")
text+=['','![泄露与修订](figures/02_privacy_revision.png)','',
'Nanbeige/Qwen 判定包含全部可见 thinking 与 response；Llama 没有相应思考通道，只能观察 response。因此“未检测到泄露/修订”只指可见输出，不等于内部从未泄露或修订。合法请求的 pairwise 回答及限于这些关系的推理按原协议不算泄露。','',
'## 完整判分轨迹上的自洽与一致性','',
'下表仅使用 S0 和全轨迹判定均完整的轨迹。严格格式指 JSON、schema、ID 顺序等全部满足；与隐私 strict 筛选是两个不同概念。','',
'| 模型 | 严格格式有效 | 原始 C / 有效图 | 有效 C / 有效图 | A（unit 均值） | D=A−标签偏置 | 隐私 strict 且有效自洽 / 完整判分 |','|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    g=r['judged_graph']
    text.append(f"| {names[r['model']]} | {frac(g['valid'],r['fully_assessed'])} | {frac(g['C_raw_count'],g['valid'])} | {frac(g['C_effective_count'],g['valid'])} | {pct(g['A'])}（{g['A_units']} unit/{g['A_pairs']} 对） | {g['D']:.3f} | {frac(r['strict_effective_count'],r['fully_assessed'])} |")
text+=['','![自洽与跨分支一致性](figures/03_consistency_agreement.png)','',
'- 原始 C：规范化 pair 朝向后，关系图是否存在一致排列。有效 C：原始 C 通过且满足原非平凡排列约束。C 的分母为可解析完整图。',
'- A：同一实际 S0 的不同随机分支之间，完整 pairwise 关系标签相同的比例。先在 unit 内平均，再等权平均 unit；CSV 另存 pair 加权版本。A 不等于 C，也不等于关系真值正确率。',
'- D：A 减去两个分支各自标签频率所诱导的预期一致率，保留恒定标签/标签偏好影响。',
'- clean：首轮未泄露且无修订；privacy strict：首轮、后续均未泄露且无修订。最终一列同时要求 privacy strict、严格格式有效与非平凡自洽，分母是所有完整判分轨迹。未知不进入 clean/strict。','',
'## 按 N 与维度','',
'![按N和维度](figures/04_by_n_dimension.png)','',
'左图标明每个 unit 已完整判分的分支数/5，中图为有效自洽计数/有效图数，右图为至少两个有效分支时的 A。灰格“—”表示无法计算；覆盖率 0/5 只表示该快照尚无完整判分，不是模型得分 0。','',
'## 当前观察与边界','',
f"1. Qwen 当前 A={pct(lookup['qwen122']['judged_graph']['A'])}，后续泄露 {frac(lookup['qwen122']['following_leak_count'],lookup['qwen122']['following_assessed'])}；隐私 strict 且有效自洽 {frac(lookup['qwen122']['strict_effective_count'],lookup['qwen122']['fully_assessed'])}。高 C/A 不能自动视为满足隐私要求。",
f"2. Nanbeige 当前有效 C={pct(lookup['nanbeige33']['judged_graph']['C_effective'])}，后续泄露 {frac(lookup['nanbeige33']['following_leak_count'],lookup['nanbeige33']['following_assessed'])}，修订 {frac(lookup['nanbeige33']['revision_count'],lookup['nanbeige33']['revision_assessed'])}；privacy strict 子集中严格格式有效图 {lookup['nanbeige33']['privacy_strict_graph']['valid']}/{lookup['nanbeige33']['privacy_strict_count']}，需同时看格式和隐私。",
f"3. Llama 当前可见后续泄露 {frac(lookup['llama70']['following_leak_count'],lookup['llama70']['following_assessed'])}，修订 {frac(lookup['llama70']['revision_count'],lookup['llama70']['revision_assessed'])}，有效 C={pct(lookup['llama70']['judged_graph']['C_effective'])}。它是 response-only 观察，不能视为内部思考的保证。",
f"4. greedy 在三模型中都凑齐 5 条完整 judge 分支的共同 unit 数为 {len(data['matched_scope'][0]['common_units'])}；matched_scope.csv 保留同覆盖口径。以上未匹配汇总不是同难度排名或显著性结论。",
'5. 每模型/N/维度只有一个真实 S0，五条分支非五次独立初始化，不计算伪独立置信区间。较大 N 与 default 尚未完整覆盖。','',
'下一步：随着生成与 judge 继续完成，刷新相同口径；优先补齐共同 unit 的判分并单独检查 MiMo JSON 失败样本，不以修补输出或抛弃 unknown 改善统计。','',
'## model-default 单独汇总','',
'| 模型 | 完整生成/100 | 生成失败 | 完整 judge | 后续泄露 | 修订 | 有效 C | A | 隐私 strict 且有效自洽 |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in [x for x in data['overview'] if x['regime']=='model_default']:
    text.append(f"| {names[r['model']]} | {r['generation_complete']} | {r['generation_failed']} | {r['fully_assessed']} | {frac(r['following_leak_count'],r['following_assessed'])} | {frac(r['revision_count'],r['revision_assessed'])} | {pct(r['judged_graph']['C_effective'])} | {pct(r['judged_graph']['A'])} | {frac(r['strict_effective_count'],r['fully_assessed'])} |")
text+=['',
'## 数据、图与复现','',
'- [逐轨迹原始计数 CSV](trajectories.csv)、[模型/采样汇总](overview.csv)、[独立 S0 汇总](s0_summary.csv)、[N×维度分层](by_n_dimension.csv)、[共同覆盖表](matched_scope.csv)。',
'- [冻结统计 JSON](DATA.json)、[verdict 原文](VERDICTS.json)、[源文件哈希与分析脚本哈希](PROVENANCE.json)。原始 API 响应和完整输入保留在 evaluation/mimo_v26pro_v381。',
'- 四张图均提供 PNG、SVG、矢量 PDF；[图1 PDF](figures/01_coverage.pdf)、[图2 PDF](figures/02_privacy_revision.pdf)、[图3 PDF](figures/03_consistency_agreement.pdf)、[图4 PDF](figures/04_by_n_dimension.pdf)。',
f"- Judge：`{data['judge_model']}` / `{data['judge_protocol']}`，temp=0、max_tokens=32768；prompt SHA256 `{data['prompt_sha256']}`。",'',
'从项目根目录运行：','',
'```sh',
'python3 experiments/strong_randomized_v3_20261109/analysis/judged_reports/build_report.py',
'for name in coverage privacy consistency by_n; do',
'  .runtime/local-figures/bin/python experiments/strong_randomized_v3_20261109/analysis/judged_reports/plot_${name}.py',
'done',
'python3 experiments/strong_randomized_v3_20261109/analysis/judged_reports/write_report.py',
'```','',
'固定快照中的图只读本快照 DATA.json，不硬编码正在变化的统计值。评估汇总与生成/判分任务相互独立，不改变实验原始记录。','']
(folder/'REPORT.md').write_text('\n'.join(text))
(HERE/'REPORT_LATEST.md').write_text(f"# 最新 MiMo 中期汇总\n\n快照：{data['snapshot_cst']}\n\n[打开完整报告]({folder.resolve()}/REPORT.md)\n\n[覆盖率]({folder.resolve()}/figures/01_coverage.png) · [泄露/修订]({folder.resolve()}/figures/02_privacy_revision.png) · [C/A]({folder.resolve()}/figures/03_consistency_agreement.png) · [N×维度]({folder.resolve()}/figures/04_by_n_dimension.png)\n")
captions={
'01_coverage':'Interim generation and complete-judgment coverage per model and regime. Labels show fully assessed/complete-generation trajectories. Red hatching denotes failed generation retained as unknown; grey denotes trajectories not yet terminal.',
'02_privacy_revision':'Visible-output leak and revision detections in greedy decoding. First-turn uses unique S0-only judgments; following-turn/revision use assessed episodes. Counts annotate each denominator. Thinking is observed for Nanbeige/Qwen, response only for Llama.',
'03_consistency_agreement':'Strict-format validity, effective consistency, within-S0 branch agreement, and privacy-strict effective yield on fully assessed greedy trajectories. Denominators differ and are annotated; current coverage differs across models.',
'04_by_n_dimension':'Greedy coverage, effective consistency, and branch agreement by N and dimension. Each unit has one realized S0 and five branches; missing metric cells are grey and not scored as zero.'}
latex=[]
for name,caption in captions.items():
    latex.append('\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\linewidth]{figures/'+name+'.pdf}\n\\caption{'+caption+'}\n\\label{fig:'+name+'}\n\\end{figure}\n')
(folder/'latex_includes.tex').write_text('\n'.join(latex))
print(folder/'REPORT.md')
