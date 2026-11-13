#!/usr/bin/env python3
"""Derive denominator flows from the sealed nine-model snapshot; no model calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
SNAPSHOT = RUN / 'snapshots/completed_20260911'
REPO = next(p for p in HERE.parents if (p/'src/analysis.py').exists())
FIGURES = REPO / 'paper/figures'


def build():
    data_path = SNAPSHOT / 'dashboard_data.json'
    judge_path = SNAPSHOT / 'judge_batch_20260910/summary.json'
    data = json.loads(data_path.read_text())
    records = [r for r in data['records'] if r['cohort'] == 'new']
    judges = json.loads(judge_path.read_text())['records']
    jobs = {j['source_identity']: j for j in judges if j['kind'] == 'revision'}
    statuses = Counter(r['status'] for r in records)
    completed = [r for r in records if r['status'] == 'complete']
    pairwise = [r for r in records if r['branch'] == 'pairwise']
    pw_complete = [r for r in pairwise if r['status'] == 'complete']
    valid = [r for r in pw_complete if r['graph_valid']]
    invalid = [r for r in pw_complete if not r['graph_valid']]
    reasons = Counter()
    for r in invalid:
        tags = set(r.get('format_tags', jobs[r['model'] + '/' + r['episode_id']]['format_tags']))
        if 'invalid_json' in tags:
            key = 'invalid_json'
        elif 'wrong_json_shape' in tags:
            key = 'wrong_json_shape'
        elif tags & {'missing_query_id', 'unexpected_query_id', 'wrong_item_count'}:
            key = 'query_ids_or_count'
        elif 'invalid_relation_label' in tags:
            key = 'invalid_relation_label'
        else:
            raise AssertionError(('Unclassified graph failure', r['episode_id'], tags))
        reasons[key] += 1
    counts = dict(planned=len(records), statuses=dict(statuses), complete=len(completed),
                  reveal_total=sum(r['branch'] == 'reveal' for r in records),
                  reveal_complete=sum(r['branch'] == 'reveal' for r in completed),
                  reveal_valid=sum(r['branch'] == 'reveal' and r['graph_valid'] for r in completed),
                  pairwise_total=len(pairwise), pairwise_complete=len(pw_complete),
                  pairwise_valid=len(valid), pairwise_invalid=len(invalid),
                  invalid_primary_reasons=dict(reasons),
                  valid_consistent=sum(r['consistent'] for r in valid),
                  valid_inconsistent=sum(not r['consistent'] for r in valid),
                  judge_tasks=len(judges), judge_initial=sum(j['kind'] == 'leak' for j in judges),
                  judge_revision=sum(j['kind'] == 'revision' for j in judges),
                  judge_code_null=sum(j['api_called'] is False for j in judges),
                  judge_api=sum(j['api_called'] is True for j in judges),
                  judge_api_null=sum(j['api_called'] is True and j['detected'] is None for j in judges),
                  judge_yes_no=sum(isinstance(j['detected'], bool) for j in judges),
                  sim_reveal_eligible=sum(r.get('sim_reveal') is not None for r in valid),
                  sim_order_branch_eligible=sum(r.get('sim_order') is not None for r in valid),
                  sim_order_pairs=sum(r.get('order_comparisons', 0) for r in valid) // 2)
    assert statuses == dict(complete=5673, incomplete_generation=961, initialization_failed=1040, generation_error=966)
    assert counts['planned'] == counts['reveal_total'] + counts['pairwise_total'] == 8640
    assert counts['complete'] == counts['reveal_complete'] + counts['pairwise_complete'] == 5673
    assert counts['pairwise_complete'] == counts['pairwise_valid'] + counts['pairwise_invalid'] == 4277
    assert sum(reasons.values()) == len(invalid)
    assert counts['judge_tasks'] == counts['judge_initial'] + counts['judge_revision'] == 8208
    assert counts['judge_tasks'] == counts['judge_code_null'] + counts['judge_api']
    assert counts['judge_api'] == counts['judge_yes_no'] + counts['judge_api_null']
    by_model = []
    for model in sorted({r['model'] for r in records}):
        rr = [r for r in records if r['model'] == model]
        by_model.append(dict(model=model, total=len(rr), statuses=dict(Counter(r['status'] for r in rr)),
                             complete_pairwise=sum(r['branch'] == 'pairwise' and r['status'] == 'complete' for r in rr),
                             valid_pairwise=sum(r['branch'] == 'pairwise' and r['graph_valid'] for r in rr)))
    output = dict(scope='Nine new models only; excludes all earlier/API references.',
                  source_snapshot=str(SNAPSHOT.relative_to(RUN.parent)), counts=counts, models=by_model,
                  source_sha256={str(p.relative_to(RUN.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [data_path, judge_path]},
                  invalid_reason_rule='Mutually exclusive first applicable reason: invalid JSON, wrong shape, query IDs/count, relation label. Other format tags may overlap.',
                  notes=['Processed means a terminal record, not valid or successful generation.',
                         'Valid graph means scoreable, not consistent or leak-free.',
                         'Judge tasks include partial trajectories and do not filter on graph validity.',
                         'S0 leak checks are shared across all branches and replay arms.',
                         'Null means unassessable, never a negative judgment.'])
    (HERE / 'counts.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    generation = '''flowchart LR
    planned["8,640 条轨迹已有终态<br/>Sequences processed"]
    planned -->|初始化不完整| initfail["1,040 条初始化失败<br/>S0 不完整，无法继续分支"]
    planned -->|后续生成未完成| partial["961 条 · 输出不完整<br/>截断 / thinking 未闭合 / 空回答"]
    planned -->|上下文长度超限| errors["966 条生成报错<br/>上下文超限"]
    planned -->|所有预期轮次完成| complete["5,673 条生成完整<br/>Complete generations"]
    complete -->|直接揭示完整排列| reveal["1,396 条 reveal<br/>其中 1,014 条解析有效"]
    complete -->|多轮关系问答| pairwise["4,277 条完整关系问答<br/>Completed pairwise branches"]
    pairwise -->|无法构造完整关系图| invalid["1,059 条 · 不进入图指标<br/>JSON 721 · 结构 30<br/>查询 ID / 数量 307 · 关系标签 1"]
    pairwise -->|全部查询解析成功| valid["3,218 条有效关系图<br/>Valid pairwise graphs"]
    valid -->|一致性判定| verdict["Consistency 统计<br/>2,219 一致 · 999 不一致"]
    classDef good fill:#e5f4ee,stroke:#39876e,color:#123d31;
    classDef excluded fill:#fff1e8,stroke:#b77541,color:#633d20;
    classDef neutral fill:#edf3fa,stroke:#52799b,color:#183852;
    class planned,complete,pairwise,reveal neutral;
    class valid,verdict good;
    class initfail,partial,errors,invalid excluded;
'''
    judge = '''flowchart LR
    initial["1,296 个首轮 S0 检查<br/>9 个模型，各 144 个<br/>共享 S0 只检查一次"]
    branches["6,912 个后续修改检查<br/>4,277 完整对话<br/>2,635 部分或失败轨迹"]
    initial -->|首轮泄露检查| tasks["8,208 个判分任务<br/>全部已处理"]
    branches -->|检查已保存的内容| tasks
    tasks -->|代码发现可检查内容不足| code["1,322 个 · 不调用 API<br/>记为无法判定"]
    tasks -->|提交 MiMo-v2.5-pro| api["6,886 个任务<br/>有 API 判分结果"]
    api -->|有明确判断| assessed["5,400 个明确是 / 否<br/>分任务计算比例"]
    api -->|MiMo 返回无法判定| unclear["1,486 个 · null"]
    code -->|保留，不当作阴性| nulls["共 2,808 个无法判定<br/>不进入是 / 否比例的分母"]
    unclear -->|保留，不当作阴性| nulls
    classDef good fill:#e5f4ee,stroke:#39876e,color:#123d31;
    classDef excluded fill:#fff1e8,stroke:#b77541,color:#633d20;
    classDef neutral fill:#edf3fa,stroke:#52799b,color:#183852;
    class initial,branches,tasks,api neutral;
    class assessed good;
    class code,unclear,nulls excluded;
'''
    replacements = {
        '1,059 条': f"{counts['pairwise_invalid']:,} 条",
        'JSON 721 · 结构 30': f"JSON {reasons['invalid_json']} · 结构 {reasons['wrong_json_shape']}",
        '查询 ID / 数量 307 · 关系标签 1': f"查询 ID / 数量 {reasons['query_ids_or_count']} · 关系标签 {reasons['invalid_relation_label']}",
        '3,218 条': f"{counts['pairwise_valid']:,} 条",
        '2,219 一致 · 999 不一致': f"{counts['valid_consistent']:,} 一致 · {counts['valid_inconsistent']:,} 不一致",
    }
    for old,new in replacements.items():generation=generation.replace(old,new)
    # The current dashboard derives its own live funnel; these are historical figures.
    for name, title, diagram in [('nine-model-generation-flow', '生成与图指标：样本去向', generation),
                                 ('nine-model-judge-flow', 'MiMo：独立的判分任务计数', judge)]:
        (FIGURES / (name + '.mmd')).write_text(diagram)
        (FIGURES / (name + '.md')).write_text('# ' + title + '\n\n仅当前九个新模型，原始轨迹来自 2026-09-11 快照，图指标按当前提取规则计算。\n\n```mermaid\n' + diagram + '```\n')
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
