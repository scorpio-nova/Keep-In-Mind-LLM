"""Independent descriptive cohort report and paired contrasts; no inference."""
from collections import Counter
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent


def contrast(values):
    rng = random.Random(20261110)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(4000))
    return {'difference_pp': 100 * sum(values) / len(values),
        'descriptive_95pct_interval_pp': [100 * means[100], 100 * means[3899]], 'scenes': len(values)}


def main():
    scores = json.loads((ROOT / 'scoring/scores.json').read_text())
    assert scores['generated'] == 680 and not scores['missing'] and not scores['errors']
    old = json.loads((ROOT.parent / 'hidden_ready_full_20261110/scoring/scores.json').read_text())
    rows = {(x['kind'], x['case_id'], x['arm']): x for x in scores['rows']}
    old_rows = {(x['kind'], x['case_id'], x['arm']): x for x in old['rows']}
    cases = json.loads((ROOT / 'data/manifest.json').read_text())['cases']
    comparisons = []
    for kind, lhs, rhs in [('base8', 'G_H_text_KV', 'G_text_reset_matched'),
        ('base32', 'G_H_text_KV', 'G_text_reset_matched'),
        ('cvrr8', 'C_description_KV', 'C_description_reset_matched')]:
        result = {'kind': kind, 'lhs': lhs, 'rhs': rhs, 'scope': 'Same description, image-conditioned cache minus text-only recoding.'}
        for metric in ['object_f1', 'horizontal_type_pair_f1']:
            result[metric] = contrast([rows[kind, c['case_id'], lhs][metric] - rows[kind, c['case_id'], rhs][metric] for c in cases])
        comparisons.append(result)
    for kind in ['base8', 'base32']:
        for arm in ['G_V_image', 'G_H_text_KV', 'G_text_reset_matched', 'G_text_fresh']:
            result = {'kind': kind, 'lhs': 'description_allowed/' + arm, 'rhs': 'neutral_process/' + arm,
                'scope': 'Same scenes/models/readout, but both preparation prompt and budget changed (2048 vs512). Not a prompt-only causal ablation.'}
            for metric in ['object_f1', 'horizontal_type_pair_f1']:
                result[metric] = contrast([rows[kind, c['case_id'], arm][metric] - old_rows[kind, c['case_id'], arm][metric] for c in cases])
            comparisons.append(result)
    (ROOT / 'PAIRED_COMPARISONS.json').write_text(json.dumps({'seed': 20261110, 'bootstrap_resamples': 4000,
        'scope': '40 paired scenes; descriptive intervals, no multiplicity adjustment.', 'comparisons': comparisons}, ensure_ascii=False, indent=2) + '\n')
    labels = {'G_V_image': '图＋描述KV可读', 'G_H_text_KV': '描述后文本KV', 'G_text_reset_matched': '同token原位置无图重算',
        'G_text_fresh': '同token紧凑位置无图重算', 'G_instruction_only': '只读生成前前缀', 'G_assistant_only': '只读描述正文KV',
        'C_native_direct': 'CVRR原生直接答', 'C_description_KV': 'CVRR描述后缓存续接',
        'C_description_reset_matched': 'CVRR同token纯文本重算', 'C_description_fresh': 'CVRR描述fresh文字', 'C_image_description': 'CVRR原图＋描述原生答'}
    lines = ['# 允许描述图片：空间KV实验', '',
        '40张固定图，N=3–10每档五图；Qwen3-VL 8B/32B各六条件，CVRR8B五个原生接口条件，共680回答＋120描述。结果独立于旧实验。', '',
        '描述prompt参考前期GPT-Astra的scene note并采用relaxed版：明确允许物体属性、空间关系、表格、编号、分析；无400词限制，2048token上限，末尾READY。最终问题与禁止描述READY实验相同、在描述后才给。', '',
        '| 模型 | 条件 | 物体F1 | 左右关系F1 | 完整顺序全对 | JSON有效 |', '|---|---|---:|---:|---:|---:|']
    for r in scores['summaries']:
        lines.append(f"| {r['kind']} | {labels[r['arm']]} | {100*r['object_f1']:.2f}% | {100*r['horizontal_type_pair_f1']:.2f}% | {100*r['exact_ordered_scene']:.1f}% | {r['valid']}/40 |")
    lines += ['', '## 相同描述：KV比文字本身多提供多少信息', '',
        '| 模型 | 物体F1差值（百分点） | 左右关系F1差值（百分点） |', '|---|---:|---:|']
    for c in comparisons[:3]:
        values = []
        for metric in ['object_f1', 'horizontal_type_pair_f1']:
            x = c[metric]; lo, hi = x['descriptive_95pct_interval_pp']
            values.append(f"{x['difference_pp']:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append(f"| {c['kind']} | {values[0]} | {values[1]} |")
    lines += ['', '区间对40张图进行配对bootstrap；不是680个独立样本。描述性、不作多重比较校正。H与同token重算都高时，成功可以由描述文字解释，不能直接归为隐藏KV的额外贡献。', '',
        '## 与不允许描述的READY实验比较', '',
        '| 模型 | 条件 | 禁止描述：关系F1 | 允许描述：关系F1 |', '|---|---|---:|---:|']
    for kind in ['base8', 'base32']:
        for arm in ['G_H_text_KV', 'G_text_reset_matched', 'G_text_fresh']:
            new = next(s for s in scores['summaries'] if s['kind'] == kind and s['arm'] == arm)
            baseline = next(s for s in old['summaries'] if s['kind'] == kind and s['arm'] == arm)
            lines.append(f"| {kind} | {labels[arm]} | {baseline['horizontal_type_pair_f1']*100:.2f}% | {new['horizontal_type_pair_f1']*100:.2f}% |")
    lines += ['', '**这里同时改变了准备prompt与预算（512→2048 token）**；只能比较这两种完整准备流程，不能把差值完全归因于纯prompt效应或内部计算量。', '', '## 描述长度、READY及预算', '']
    prep_stats = {}
    for kind in ['base8', 'base32', 'cvrr8']:
        records = [json.loads(p.read_text()) for p in (ROOT / 'results' / kind).glob('*_preparation.json')]
        answers = [json.loads(p.read_text()) for p in (ROOT / 'results' / kind).glob('*.json') if '_G_' in p.name or '_C_' in p.name]
        x = {'descriptions': len(records), 'ready': sum(p['ready_observed'] for p in records),
            'token_min': min(p['preparation_tokens'] for p in records), 'token_max': max(p['preparation_tokens'] for p in records),
            'description_budget_hits': sum(p['stop_reason'] == 'budget' for p in records),
            'answer_budget_hits': sum(p['hit_token_budget'] for p in answers)}
        prep_stats[kind] = x
        lines.append(f"- {kind}：{x['ready']}/40 READY；描述{x['token_min']}–{x['token_max']} token，{x['description_budget_hits']}/40描述触预算，{x['answer_budget_hits']}份最终答案触预算。全部保留，不作答案质量重采样。")
    (ROOT / 'PREPARATION_AUDIT.json').write_text(json.dumps(prep_stats, indent=2) + '\n')
    lines += ['', '## CVRR接口与结果边界', '',
        'CVRR以图像＋描述任务做官方T4循环prefill，随后描述生成与缓存续接阶段使用question-only replacement cache，里面没有原始视觉token。其“描述后缓存续接”不同于普通Qwen保留视觉条件化文本KV后遮挡图片；CVRR五条件单独报告，不当作相同六臂或架构因果比较。纯文本reset在同一native backbone上关闭recurrence-only adapter计算；fresh不重新带图循环；原图＋描述条件重新走官方T4。', '',
        '若CVRR原生直接回答或图＋描述正基线很弱，则其循环机制有效性仍无法由这组结果判断。开发中出现BF16批量重放的数值差异，原始错误与五臂输出保留；改为逐token原调度重放原描述token做审计，不重新生成描述或答案，不降低容差。', '',
        '指标是严格颜色＋形状物体清单F1、屏幕左右类型关系F1与整图顺序，不是原IR3D官方3D或Blender指标。同类型重复对象内部关系不计。40图已被项目用过，每N仅五图，曲线是描述性结果。描述内容允许出错，READY不证明已经理解完整。', '',
        '文件：scoring/scores.json、curves/、PAIRED_COMPARISONS.json、PREPARATION_AUDIT.json；完整性和备份见FINAL_AUDIT.json及FINAL_BACKUPS.json。完整case：[允许描述的三模型实验](http://127.0.0.1:8768/describe-full/)。']
    (ROOT / 'FINAL_REPORT.md').write_text('\n'.join(lines) + '\n')
    print('Final descriptive report generated.')


if __name__ == '__main__':
    main()
