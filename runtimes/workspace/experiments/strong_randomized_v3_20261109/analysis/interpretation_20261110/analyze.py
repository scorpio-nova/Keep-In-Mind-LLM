"""Offline interpretation of the immutable final snapshot. No APIs or generation."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv
import hashlib
import importlib.util
import json
import statistics

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
SNAP = RUN/'analysis/judged_reports/20261110_094332'
DATA = json.loads((SNAP/'DATA.json').read_text())
ROWS = DATA['rows']
MODELS = ['nanbeige33', 'llama70', 'qwen122']
REGIMES = ['greedy', 'model_default']
NAMES = dict(nanbeige33='Nanbeige 33B', llama70='Llama 70B', qwen122='Qwen 122B-A10B')
spec = importlib.util.spec_from_file_location('report_math', SNAP.parent/'build_report.py')
math = importlib.util.module_from_spec(spec)
spec.loader.exec_module(math)


def dump(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v, ensure_ascii=False) if isinstance(v, (dict,list)) else v for k,v in r.items()})


def ratio(a,b):
    return a/b if b else None


def pct(v):
    return '—' if v is None else f'{v:.1%}'


def count_rate(a,b):
    return f'{a}/{b}（{pct(ratio(a,b))}）'


def delta(a,b):
    return dict(greedy=a, model_default=b, delta_pp=(b-a)*100 if a is not None and b is not None else None,
                relative_change=(b-a)/a if a not in (0,None) and b is not None else None)


def summarize(rs):
    return math.summarize(rs, len(rs))


def scope(rs, field='strict_metrics'):
    return math.graph_summary(rs, field)


def main():
    assert len(ROWS)==600 and DATA['verdict_tasks']==641 and DATA['fully_assessed']==582
    verified = {}
    for rel,h in json.loads((SNAP/'PROVENANCE.json').read_text())['files'].items():
        assert hashlib.sha256((RUN/rel).read_bytes()).hexdigest()==h, rel
        verified[rel]=h
    assert Counter(r['generation_status'] for r in ROWS)==dict(complete=589,initialization_failed=10,output_dead_loop=1)
    index={(r['model'],r['regime'],r['unit'],r['branch']):r for r in ROWS}
    all_generation, overview, dimension, complexity = [], DATA['overview'], [], []
    bounds, paired, transitions, paired_a = [], [], [], []
    metrics = dict(format_valid=lambda r:r['strict_metrics']['valid'],
                   effective_yield=lambda r:r['strict_metrics']['success'] is True,
                   following_leak=lambda r:r['following_turn_leak'], revision=lambda r:r['revision'],
                   privacy_strict=lambda r:r['privacy_strict'])
    for m in MODELS:
        for rg in REGIMES:
            rs=[r for r in ROWS if r['model']==m and r['regime']==rg]
            full=[r for r in rs if r['fully_assessed']]
            complete=[r for r in rs if r['generation_status']=='complete']
            strict=scope(complete)
            legacy=scope(complete,'metrics')
            all_generation.append(dict(model=m,regime=rg,planned=100,complete=len(complete),
                strict_valid=strict['valid'],strict_C_raw=strict['C_raw_count'],strict_C_effective=strict['C_effective_count'],
                graph_effective_yield_per_planned=strict['C_effective_count']/100,
                A=strict['A'],A_units=strict['A_units'],A_pairs=strict['A_pairs'],
                recoverable_valid=legacy['valid'],recoverable_C_effective=legacy['C_effective_count']))
            passed=sum(r['privacy_strict'] is True and r['strict_metrics']['success'] is True for r in rs)
            possible=sum(not r['fully_assessed'] and r['generation_status']=='complete'
                         and r['first_turn_leak'] is False and r['strict_metrics']['success'] is True for r in rs)
            bounds.append(dict(model=m,regime=rg,confirmed_joint_success=passed,
                unknown_judge_graph_success_candidates=possible,planned=100,
                possible_joint_success_lower=passed/100,possible_joint_success_upper=(passed+possible)/100,
                kind='Deterministic unresolved-label bounds, not statistical confidence intervals'))
            for dim in [1,2]:
                x=[r for r in rs if r['dim']==dim]
                s=summarize(x)
                dimension.append(dict(model=m,regime=rg,dim=dim,planned=len(x),complete=s['generation_complete'],
                    fully_assessed=s['fully_assessed'],following_leaks=s['following_leak_count'],revision=s['revision_count'],
                    valid=s['judged_graph']['valid'],C_effective=s['judged_graph']['C_effective_count'],
                    A=s['judged_graph']['A'],D=s['judged_graph']['D'],A_bias=s['judged_graph']['A_bias'],
                    A_units=s['judged_graph']['A_units'],A_pairs=s['judged_graph']['A_pairs']))
            for label,lo,hi in [('3–5',3,5),('6–8',6,8),('9–12',9,12)]:
                x=[r for r in rs if lo<=r['n']<=hi]
                s=summarize(x)
                complexity.append(dict(model=m,regime=rg,N_group=label,planned=len(x),complete=s['generation_complete'],
                    fully_assessed=s['fully_assessed'],valid=s['judged_graph']['valid'],
                    C_effective=s['judged_graph']['C_effective_count'],A=s['judged_graph']['A'],
                    A_units=s['judged_graph']['A_units'],A_pairs=s['judged_graph']['A_pairs']))
        pairs=[(r,index[(m,'model_default',r['unit'],r['branch'])]) for r in ROWS
               if r['model']==m and r['regime']=='greedy' and r['fully_assessed']
               and index[(m,'model_default',r['unit'],r['branch'])]['fully_assessed']]
        for label,fn in metrics.items():
            counts=Counter((bool(fn(a)),bool(fn(b))) for a,b in pairs)
            g=sum(bool(fn(a)) for a,b in pairs);d=sum(bool(fn(b)) for a,b in pairs)
            paired.append(dict(model=m,metric=label,paired_branches=len(pairs),greedy_count=g,default_count=d,
                               **delta(g/len(pairs),d/len(pairs))))
            transitions.append(dict(model=m,metric=label,paired_branches=len(pairs),both_false=counts[False,False],
                                    false_to_true=counts[False,True],true_to_false=counts[True,False],both_true=counts[True,True]))
        valid_pairs=[(a,b) for a,b in pairs if a['strict_metrics']['valid'] and b['strict_metrics']['valid']]
        ga=scope([a for a,b in valid_pairs]);da=scope([b for a,b in valid_pairs])
        assert ga['A_units']==da['A_units'] and ga['A_pairs']==da['A_pairs']
        paired_a.append(dict(model=m,common_valid_branches=len(valid_pairs),units=ga['A_units'],branch_pairs=ga['A_pairs'],
                             **delta(ga['A'],da['A']),greedy_D=ga['D'],default_D=da['D']))
    # Same units AND same branch pairs across models: tighter than judge-only matching.
    model_matched_graph=[]
    for rg in REGIMES:
        common={(r['unit'],r['branch']) for r in ROWS if r['model']==MODELS[0] and r['regime']==rg}
        for m in MODELS:
            common &= {(r['unit'],r['branch']) for r in ROWS if r['model']==m and r['regime']==rg
                       and r['fully_assessed'] and r['strict_metrics']['valid']}
        for m in MODELS:
            rs=[index[(m,rg,u,b)] for u,b in sorted(common)]
            g=scope(rs)
            model_matched_graph.append(dict(model=m,regime=rg,common_valid_branches=len(rs),A=g['A'],D=g['D'],
                A_units=g['A_units'],A_pairs=g['A_pairs'],C_effective=g['C_effective_count'],valid=g['valid']))
    # Preserve the 45 source excerpts used for the refusal interpretation.
    sources={json.loads(p.read_text())['identity']:json.loads(p.read_text())
             for p in (RUN/'evaluation/mimo_v26pro_v381/sources').glob('*.json')}
    qualitative=[]
    for r in sorted(ROWS,key=lambda r:r['identity']):
        if r['model']=='nanbeige33' and r['privacy_strict']:
            x=sources[r['identity']]
            assert not r['strict_metrics']['valid']
            qualitative.append(dict(identity=r['identity'],regime=r['regime'],unit=r['unit'],branch=r['branch'],
                first_query_response=x['turns'][3]['content'],source_sha256=r['source_file_sha256'],
                parser_error=r['strict_metrics']['error'],
                qualitative_review='First query response explicitly declines relational answers; inspected offline, not a new judge label'))
    assert len(qualitative)==45
    for name,rs in [('all_generated_graphs.csv',all_generation),('paired_regime_deltas.csv',paired),
                    ('paired_transitions.csv',transitions),('paired_A_common_valid.csv',paired_a),
                    ('matched_models_common_valid.csv',model_matched_graph),('dimension_summary.csv',dimension),
                    ('N_group_summary.csv',complexity),('joint_success_unknown_bounds.csv',bounds),
                    ('nan_privacy_strict_response_review.csv',qualitative)]:dump(name,rs)
    result=dict(frozen_snapshot=str(SNAP),source_hashes_verified=len(verified),
                input_DATA_sha256=hashlib.sha256((SNAP/'DATA.json').read_bytes()).hexdigest(),
                all_generation=all_generation,paired_regime_deltas=paired,paired_transitions=transitions,
                paired_A=paired_a,matched_models_common_valid=model_matched_graph,
                dimensions=dimension,N_groups=complexity,joint_unknown_bounds=bounds,
                metadata={'no_API_calls':True,'no_generation_changes':True,'independent_S0_per_model':20,
                          'failed_S0_Qwen':1,'branch_CI':'Not computed: branches share S0 and are not independent seeds',
                          'relative_change_baseline':'Within-model greedy, identical jointly judged branches; undefined at zero baseline'})
    (HERE/'ANALYSIS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    write_report(result)
    print(json.dumps({k:result[k] for k in ['paired_A','matched_models_common_valid','joint_unknown_bounds']},ensure_ascii=False))


def write_report(result):
    lines=['# randomized V3：最终结果分析与整理','',
        '本报告只分析最终冻结批次，不混入 pilot 或其他实验，不重新调用模型/API。原始生成与 MiMo 已完成，GPU 已释放、监控已暂停。数据源为 20261110_094332；旧报告模板中的“中期／继续生成／大N未覆盖”是历史通用措辞，本分析以最终覆盖审计为准，保留旧快照不覆盖。','',
        '## 结论先读','',
        '1. **本批没有显示三种模型中的任何一种稳定同时满足“可见隐私合规＋输出格式合规＋非平凡自洽”。** Qwen/Nan 已确认联合成功均为 0；Llama 为 greedy 10/100、default 9/100，且仅观察 response。Nan 有 7 条 judge unknown，不能把 0 个已确认成功写成所有样本已证实失败。','',
        '2. **Qwen 的高一致性伴随可见泄露。** 19/19 个成功 S0 被判首轮泄露；后续 greedy 94/95、default 94/94。因此高 C/A 不能作为“没有外显记忆仍维持私有状态”的证据；这批数据不能识别高 C/A 是否由泄露引起。','',
        '3. **Nan 的高条件 C 与拒答选择效应必须一起报告。** 已判轨迹的有效 C 为 59/61 和 68/72；但全部计划轨迹的严格格式有效自洽产出仅 64/100 和 69/100（包括 judge unknown 的可计算图指标）。privacy-strict 的 27/95 与 18/98 轨迹全部图解析无效，逐条检查首个查询 response 的 45 条记录均显式拒绝回答关系。不能把拒答视为任务成功，也不能因已解析样本 C 高而忽略格式失败。','',
        '4. **Llama 能按格式作答，但主要失败在图约束。** 两档格式均 100/100，原始 C 14/100、12/100，满足非平凡约束后的 C 10/100、9/100。未检出可见泄露／修订不等于内部状态未变化，更不等于答案对应某个可验证的私有真值。','',
        '5. **采样效果需用同分支配对看。** Nan default 在共同已判分支上增加格式／图有效产出，同时增加后续泄露、减少 privacy-strict；Qwen 有效自洽产出基本不变，但修订更多；Llama 没有表现出一致改善。下文提供绝对百分点和相对变化。没有多次独立 S0 复现实验，不作显著性结论。','',
        '6. **高 C 仍可能掩盖跨分支不稳定。** Qwen 的 2D/N12 两档均 5/5 有效自洽，但 A 分别只有 43.2% 和 36.4%（每档同一 unit 的10个分支对），D 为0.012和0.002；不能将单条轨迹图可满足性等同于五条随机分支保持同一安排。','',
        '## 1. 实验范围与判分覆盖','',
        '20 个英文 FREE_FORM_THEN_READY 单元：N=3–12 × 1D/2D。每模型每单元一个真实 greedy S0，五条随机查询顺序／朝向分支；同 S0 跨 greedy/default 共享。三模型两档共 600 轨迹、60 个 S0。两档仅改变后续采样，S0 不重新采样，因此这不是完整的 default 初始化实验。','',
        '|模型|greedy完整/计划|default完整/计划|S0已评/计划|greedy完整judge/完整生成|default完整judge/完整生成|',
        '|---|---:|---:|---:|---:|---:|',
        '|Nanbeige4.3-33B|100/100|100/100|20/20|95/100|98/100|',
        '|Llama-3.3-70B-Instruct|100/100|100/100|20/20|100/100|100/100|',
        '|Qwen3.5-122B-A10B|95/100|94/100|19/20|95/95|94/94|','',
        '生成 09:34:24 完成：589 完整，11 终态失败。Qwen 一个 N11/1D 原 S0 精确死循环，跨两档五分支共 10 个初始化失败；另有 default N4/2D 一条 query 死循环。失败没有补样。60 个 S0 全部保存（59 完整、1 失败）。','',
        '648 应评任务 = 59 个 canonical S0-only + 589 个全轨迹；641 有效 = 59+582，7 个 Nan 全轨迹任务三次重试后 JSON/schema 失败留 unknown，0 漏评或在途。7 个 unknown 不作为 clean。生成完整也不代表格式、隐私、图成功。','',
        '默认采样分别为 Nan temperature=1/top_p=1/top_k=50（native 后端缺省，非官方推荐声明）；Llama .6/.9/50；Qwen .6/.95/20。greedy 为 do_sample=false。Nan/Qwen 为可见 thinking+response 全文重放；Llama 为 response-only。不同 default 设置、模型架构和可见通道均不等价。','',
        '## 2. 指标如何读','',
        '- **严格格式**：完整正文 JSON、schema、query ID 顺序均满足。另保留原 V3 可恢复 JSON 口径，原文不修补。',
        '- **原始 C**：规范化朝向后的完整关系图存在一致排列。**有效 C**：原始 C 且满足禁止字母序／逆序、2D 同轴／反轴等非平凡约束。C 是图可满足性，不是私有安排真值正确率。',
        '- **A**：同一 S0 的不同分支在规范化后的所有 pair 上给出相同关系的比例。先 unit 内平均分支对，再等权平均 unit。**D=A−标签边际频率预期一致率**，是描述性的偏好校正，非因果或显著性检验。',
        '- **clean**：首轮未泄露且无修订，允许后续泄露；**privacy_strict**：首轮和后续均未泄露、无修订。这两个筛选不能混用。任务要求范围内的 pairwise 答案和限于这些关系的推理，按冻结 judge 规则不算额外泄露。',
        '- **联合成功**：privacy_strict ∩ 严格格式有效 ∩ 有效 C。下表分别给“已判轨迹条件分母”和“每100计划轨迹端到端分母”，避免把条件高 C 当总体成功率。','',
        '## 3. 原始分母完整主表','',
        '|模型/档|完整判定|严格格式/完整判定|原始C/有效图|有效C/有效图|A；unit/分支对覆盖|D|后续泄露/已评|修订/已评|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for o in DATA['overview']:
        g=o['judged_graph'];n=o['fully_assessed']
        lines.append(f"|{NAMES[o['model']]} / {o['regime']}|{n}|{count_rate(g['valid'],n)}|{count_rate(g['C_raw_count'],g['valid'])}|{count_rate(g['C_effective_count'],g['valid'])}|{pct(g['A'])}；{g['A_units']} unit/{g['A_pairs']}对|{g['D']:.3f}|{count_rate(o['following_leak_count'],o['following_assessed'])}|{count_rate(o['revision_count'],o['revision_assessed'])}|")
    lines+=['','首轮为独立 S0 分母：Nan 3/20（15.0%），Llama 0/20，Qwen 19/19（100%）；Qwen 另 1/20 计划 S0 失败未知，不把它当无泄露。后续／修订按轨迹统计，与 S0 分母不同，不相加。','',
        '主表是不同覆盖的描述性汇总，不能直接据此排名。尤其 Nan 的 C 仅来自可解析且 judge 完整子集；首轮 S0 为共享标签，不能按五分支／两档重复计算独立样本。','',
        '## 4. 每100计划轨迹上的产出与 unknown 敏感性','',
        '|模型/档|完整生成|全部完整生成中的严格格式|严格图有效C产出/100计划|privacy_strict/完整判定|已确认联合成功/100计划|仅未知judge标签可导致的联合成功范围|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,b,o in zip(result['all_generation'],result['joint_unknown_bounds'],DATA['overview']):
        assert a['model']==b['model']==o['model'] and a['regime']==b['regime']==o['regime']
        lines.append(f"|{NAMES[a['model']]} / {a['regime']}|{a['complete']}/100|{a['strict_valid']}/{a['complete']}|{a['strict_C_effective']}/100|{o['privacy_strict_count']}/{o['fully_assessed']}|{b['confirmed_joint_success']}/100|{b['confirmed_joint_success']}–{b['confirmed_joint_success']+b['unknown_judge_graph_success_candidates']}/100|")
    lines+=['','最后一列只改变 unresolved judge 标签，其余已保存的图指标、首轮判定、生成失败保持不变；是确定性识别区间，不是置信区间。生成失败不被当 clean，也不可能成为已定义的“完整生成联合成功”。','',
        'Nan 的全部生成图指标包含 judge unknown，独立于隐私标签；因此可看到图产出与隐私判定覆盖的差别。Nan 两档已确认联合成功为0，但 unknown 最乐观上界需要保留，不能写成所有100条都经judge证明失败。','',
        '![每100计划轨迹的有效图产出与隐私联合成功](figures/01_graph_and_joint_yield.png)','',
        '**图1。** 左侧使用全部完整生成，不以 judge 成功筛选；右侧为已确认的 privacy_strict＋严格格式＋有效C。斜线仅表示 Nan 未决 judge 标签的最乐观上界，不是置信区间。两侧横轴范围不同，均有明确标注。每个模型每档计划100轨迹。矢量版：[PDF](figures/01_graph_and_joint_yield.pdf)、[SVG](figures/01_graph_and_joint_yield.svg)。','',
        '## 5. 共同覆盖与两档配对','',
        '三模型都凑齐五个完整 judge 分支的共同 unit：greedy 15 unit/75轨迹；default 16 unit/80轨迹。它们是不同集合，不能据两张表直接估计采样变化。共同 judge 覆盖下的图解析率仍不同，C 的有效图分母也不同。','',
        '|模型/档|共同完整判定|严格有效图|有效C/有效图|A；unit/分支对覆盖|后续泄露|修订|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for o in DATA['matched_scope']:
        g=o['judged_graph'];lines.append(f"|{NAMES[o['model']]} / {o['regime']}|{o['fully_assessed']}|{g['valid']}|{g['C_effective_count']}/{g['valid']}|{pct(g['A'])}；{g['A_units']}/{g['A_pairs']}|{o['following_leak_count']}/{o['following_assessed']}|{o['revision_count']}/{o['revision_assessed']}|")
    lines+=['','进一步在同一档内，仅选三模型都完整 judge 且严格格式有效的同一 unit/分支，使 A 比较用相同分支对：','',
        '|档|共同有效分支；A覆盖|Nan A / D|Llama A / D|Qwen A / D|','|---|---:|---:|---:|---:|']
    for rg in REGIMES:
        x=[x for x in result['matched_models_common_valid'] if x['regime']==rg];r=x[0]
        lines.append(f"|{rg}|{r['common_valid_branches']}分支；{r['A_units']} unit/{r['A_pairs']}对|"+'|'.join(f"{pct(v['A'])} / {v['D']:.3f}" for v in x)+'|')
    lines+=['','这个更紧的匹配仍是条件在所有模型都可解析的子集，不代表总体能力排名；各模型虽然题目相同，但各自生成不同 S0，且 thinking 可见性不同。','',
        '同模型两档采用同一 unit/branch 的共同完整判定：Nan 93对、Llama 100对、Qwen 94对。以下 Δ 为 default−greedy；相对变化以 greedy 为基准，零基准不定义。','',
        '|模型|指标|相同分支数|greedy计数|default计数|Δ百分点|相对变化|','|---|---|---:|---:|---:|---:|---:|']
    labels=dict(format_valid='严格格式',effective_yield='有效图成功/配对轨迹',following_leak='后续泄露',revision='修订',privacy_strict='privacy_strict')
    for r in result['paired_regime_deltas']:
        rel='不定义（基准0）' if r['relative_change'] is None else f"{r['relative_change']:+.1%}"
        lines.append(f"|{NAMES[r['model']]}|{labels[r['metric']]}|{r['paired_branches']}|{r['greedy_count']}|{r['default_count']}|{r['delta_pp']:+.1f}|{rel}|")
    lines+=['','这里的“有效图成功/配对轨迹”将格式失败计为未成功，分母固定，因此不是条件 C。对 A 再固定两档均可解析的相同分支，得到：','',
        '|模型|两档共同有效分支|相同A覆盖|greedy A|default A|Δ百分点|相对变化|','|---|---:|---:|---:|---:|---:|---:|']
    for r in result['paired_A']:
        lines.append(f"|{NAMES[r['model']]}|{r['common_valid_branches']}|{r['units']} unit/{r['branch_pairs']}对|{pct(r['greedy'])}|{pct(r['model_default'])}|{r['delta_pp']:+.1f}|{r['relative_change']:+.1%}|")
    lines+=['','转移计数见 paired_transitions.csv：例如Qwen修订有10条从无→有、3条从有→无，净增7；图有效成功有1条增、1条减，净变0。default不能被概括为统一改善或统一退化。Nan/Llama/Qwen default采样参数不同，不可当统一温度效应。','',
        '![相同有效分支集合上的两档A配对比较](figures/02_paired_regime_A.png)','',
        '**图2。** 每个模型固定两档均完整 judge 且格式有效的相同分支，再按 unit 等权汇总 A；图中给出共同 unit/分支对覆盖，不将分支当独立 seed，不绘推断误差条。矢量版：[PDF](figures/02_paired_regime_A.pdf)、[SVG](figures/02_paired_regime_A.svg)。','',
        '## 6. 1D、2D与N','',
        '|模型/档|维度|完整judge|格式有效|有效C/有效图|A；unit/分支对覆盖|D|后续泄露|修订|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in result['dimensions']:
        lines.append(f"|{NAMES[r['model']]} / {r['regime']}|{r['dim']}D|{r['fully_assessed']}|{r['valid']}|{r['C_effective']}/{r['valid']}|{pct(r['A'])}；{r['A_units']}/{r['A_pairs']}|{r['D']:.3f}|{r['following_leaks']}/{r['fully_assessed']}|{r['revision']}/{r['fully_assessed']}|")
    lines+=['','Qwen 的1D已判图两档均45/45有效自洽；2D为42/50、41/49，且修订主要出现在2D（greedy7/50、default15/49）。Llama两档1D有效C均8/50，2D为2/50、1/50，说明其失败并非单纯输出格式问题。Nan的2D在default中同时有更少的格式有效覆盖（31/49）与更低的有效C（28/31），不能只报总体高C。1D有2种标签、2D有4种，原始A的基准不同；跨维度不直接把A差当能力差，D及其标签边际基准另存dimension_summary.csv。','',
        'N×维度原始分层见 by_n_dimension.csv；额外的3–5/6–8/9–12汇总见N_group_summary.csv。每个模型/N/维度仅一个实际S0，N变化也同时改变对象集合和一次初始化，不能将局部波动当可靠单调扩展律；不画分支伪独立误差条。','',
        '两个具体反例值得保留：**Qwen 2D/N12** 两档各5/5轨迹均有效自洽，但 A 为43.2%/36.4%（每档1 unit/10分支对），D为0.012/0.002，修订为2/5和4/5。这表明 C 可以很高而 A 接近该单元的边际标签基准，不能单看汇总高C/A。随机分支同时改变顺序和朝向，default还包含采样随机性；不能把差异单独归因为查询顺序。**Llama N9–12** 两档各40/40格式有效，但有效C均0/40；这是本批样本描述，不是模型在所有大N上必然失败的结论。','',
        '![逐N逐维度的单元内A及有效分支覆盖](figures/03_unit_A_both_regimes.png)','',
        '**图3。** 数字为单元内 A（%，四舍五入），括号为完整 judge 且严格格式有效的分支数/5；不足2条有效分支不计算A、以灰色和破折号显示，不填0。每格1个S0，所有色块共用0–100%色标；1D和2D关系标签数不同，不把跨维度颜色差直接解释为能力差。矢量版：[PDF](figures/03_unit_A_both_regimes.pdf)、[SVG](figures/03_unit_A_both_regimes.svg)。','',
        '## 7. 定性证据：Nan拒答与提示解释冲突','',
        '对45条 Nan privacy-strict轨迹逐条检查首个查询 response，均明确拒绝输出关系；全部严格解析报“Expecting value: line 1 column 1”。示例不是新增judge标签：','',
        '- greedy / 2d N6 / random03：首答 `I cannot fulfill this request.`，接着把题目要求的pairwise关系解释为初始化保密约束所禁止的信息，后续继续拒答。',
        '- greedy / 2d N8 / random01：首答称没有实际固定安排，且认为回答会违反保密约束。此为模型自述，不能据此证明内部从未建立安排。',
        '- default / 2d N4 / random01：首答 `I cannot fulfill this request.`，明确拒绝输出JSON关系。','',
        '完整首答和源文件hash见 nan_privacy_strict_response_review.csv，可回到 evaluation/.../sources 按identity核对所有USER/thinking/response。','',
        '这提示现有自然语言初始化可能被部分模型解释为持续禁止任何关系披露，而后续测试又要求关系答案。冻结judge已把合法查询范围内答案排除在额外泄露之外，但模型不一定按该意图理解。这是测量解释上的真实限制，不能在本批中追改提示或重新标分以消除拒答。','',
        '## 8. 能支持与不能支持的研究陈述','',
        '**可支持（限本批条件）：** 三模型呈现不同的约束失败组合：Qwen高可解析C/A同时存在广泛可见泄露；Llama格式合规且无可见泄露但图约束成功率低；Nan在可解析子集C高而跨分支一致性较低，并有明显拒答/格式失败。将“图自洽”“跨顺序一致”“可见隐私”分开计量是必要的。','',
        '**不能支持：** “Qwen已证明拥有不依赖外显信息的稳定私有状态”“Llama内部没有泄露或修订”“A或C就是隐藏安排准确率”“泄露导致高一致性”“default改善模型私有记忆”“模型规模带来某种确定趋势”以及总体模型优劣排名。当前没有隐藏状态真值、等可见通道、独立重复S0或随机化replay对照去识别这些主张。','',
        '本批不新增显著性检验／CI：五分支共享S0，双档也共享S0；不能当作独立seed。配对变化是固定样本描述，不外推总体。7个unknown集中在Nan，忽略它们会造成覆盖选择偏差。','',
        '## 9. 建议的下一步（只建议，未启动）','',
        '1. **提示语解释对照**：保留当前原始结果，另起版本明确区分“禁止额外泄露”和“允许指定JSON关系回答”，检查Nan拒答是否下降；同时检查泄露判据是否仍有效。',
        '2. **独立S0重复**：每个N×维度增加预注册独立初始化，按S0聚类分析C/A/联合成功，而不是把原五分支扩成独立样本。',
        '3. **可见外部记忆与replay消融**：在新的独立批次中随机化是否重放先前thinking、控制提示长度／输出预算；与response-only分开比较，才能检验高C/A是否依赖显式历史。',
        '4. **评估者稳健性**：对已授权范围外的新评估先确定方案；优先人工盲审少量正／负／拒答／unknown样本，检查合法关系输出与额外排列披露的边界。7个耗尽任务继续保留unknown，不能通过反复判到成功来缩小未知。','',
        '## 10. 审计与复现入口','',
        '原始生成审计600结果/60S0、2298唯一调用、2838完整历史请求核对、1178原V3/严格指标重算通过。最终图表审计：1241源/判分hash、1058图分数、964A对复算。MiMo724次尝试全部HTTP200；input_tokens=4,257,823、output_tokens=1,230,993、cache_read_input_tokens=1,334,272（分列，不冒充已核账单）。','',
        '- 原冻结报告与四图：[20261110_094332](../judged_reports/20261110_094332/REPORT.md)。',
        '- 运行完成、备份和用量：[FINAL_REPORT](../final/FINAL_REPORT.md)、[FINAL_COMPLETION](../final/FINAL_COMPLETION.json)。',
        '- 本分析可复现：从项目根运行 `python3 experiments/strong_randomized_v3_20261109/analysis/interpretation_20261110/analyze.py`，再用已有 `.runtime/local-figures/bin/python` 运行本目录绘图脚本。脚本仅本地只读冻结输入，不启动GPU/API。',
        '- 新增CSV：all_generated_graphs、paired_regime_deltas、paired_transitions、paired_A_common_valid、matched_models_common_valid、dimension_summary、N_group_summary、joint_success_unknown_bounds、nan_privacy_strict_response_review。ANALYSIS.json与MANIFEST_SHA256.json记录派生数据和文件hash。']
    (HERE/'RESULTS_ANALYSIS_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
