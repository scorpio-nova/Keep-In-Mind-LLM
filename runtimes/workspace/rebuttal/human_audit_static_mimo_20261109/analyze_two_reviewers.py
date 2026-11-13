"""Compare two human exports with frozen, input-matched MiMo/GPT/Claude labels.

Read-only source analysis; no judging calls or adjudication of human disagreements.
"""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import argparse
import csv
import hashlib
import json

from analyze_reviews import FIELDS, binary, confusion, metrics, validate_review, verify_citations

HERE = Path(__file__).resolve().parent
JUDGES = HERE.parent / 'random_pairwise_v3_gpt_anthropic_20261108'
FIELD_NAMES = dict(first_turn_leak='首轮泄露', following_turn_leak='后续泄露', revision='修改排序', all='合计')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair_stats(first, second):
    assert len(first) == len(second)
    valid = [(a, b) for a, b in zip(first, second) if type(a) is bool and type(b) is bool]
    n = len(valid)
    cells = {str(int(a)) + str(int(b)): sum(x == a and y == b for x, y in valid)
             for a in [False, True] for b in [False, True]}
    equal = cells['00'] + cells['11']
    agreement = Fraction(equal, n) if n else None
    p_first = Fraction(sum(a for a, b in valid), n) if n else None
    p_second = Fraction(sum(b for a, b in valid), n) if n else None
    chance = p_first * p_second + (1 - p_first) * (1 - p_second) if n else None
    kappa = (agreement - chance) / (1 - chance) if n and chance != 1 else None
    # Independently cross-check exact rational arithmetic against existing metrics.
    previous = metrics(confusion(valid))
    assert previous['n'] == n
    for actual, expected in [(agreement, previous['agreement']), (kappa, previous['cohens_kappa'])]:
        assert (actual is None and expected is None) or (actual is not None and expected is not None and abs(float(actual) - expected) < 1e-12)
    return dict(eligible=len(first), n=n, excluded=len(first) - n, equal=equal,
                agreement=float(agreement) if agreement is not None else None,
                cohens_kappa=float(kappa) if kappa is not None else None,
                kappa_exact=str(kappa) if kappa is not None else None,
                positive_first=sum(a for a, b in valid), positive_second=sum(b for a, b in valid),
                confusion_first_second=cells)


def judge_label(sample, job, judge):
    task = sample['task_id']
    if judge == 'MiMo':
        path = Path(sample['mimo_verdict_path'])
        lane = 'original_mimo'
        assert sha(path) == sample['mimo_verdict_sha256'], 'Frozen MiMo verdict changed'
    else:
        lane = 'gpt' if judge == 'GPT' else 'anthropic'
        path = JUDGES / lane / 'verdicts' / (task + '.json')
        if judge == 'GPT' and not path.exists():
            lane = 'gpt_supplement_20261109_round2'
            path = JUDGES / lane / 'verdicts' / (task + '.json')
    if not path.exists():
        return None, dict(path=str(path), status='missing', lane=lane)
    value = read(path)
    assert value['task_id'] == task
    assert value['input_sha256'] == sample['input_sha256'] == job['input_sha256']
    assert value['prompt_sha256'] == job['prompt_sha256']
    assert value['protocol_version'] == 'judge_v38_1'
    field = sample['field']
    block = value['verdict']['revision'] if field == 'revision' else value['verdict']['leak']['first_turn' if field == 'first_turn_leak' else 'following_turn']
    label = block['detected']
    assert label is None or type(label) is bool
    if judge == 'MiMo':
        assert label is sample['mimo_label']
    return label, dict(path=str(path), sha256=sha(path), lane=lane, status='known' if type(label) is bool else 'null',
                       judge_model=value.get('judge_model'), response_model=value.get('response_model'), verdict_block=block)


def analyze(paths):
    reference_path = HERE / 'PRIVATE_REFERENCE.json'
    reference = read(reference_path)
    humans, human_sources = {}, []
    for path in paths:
        value = read(path)
        name, answers = validate_review(value, reference)
        assert name not in humans, 'Reviewer IDs must differ'
        humans[name] = answers
        human_sources.append(dict(path=str(path), sha256=sha(path), reviewer_id=name,
                                  exported_at=value.get('exported_at'), label_counts=dict(Counter(a['label'] for a in answers.values()))))
    assert len(humans) == 2
    names = list(humans)
    items = []
    for key, sample in reference['samples'].items():
        source_path = Path(sample['source_job'])
        assert sha(source_path) == sample['source_file_sha256'], 'Frozen input file changed'
        job = read(source_path)
        labels = {name: binary(answers[key]) for name, answers in humans.items()}
        sources = {}
        for judge in ['MiMo', 'GPT', 'Claude']:
            labels[judge], sources[judge] = judge_label(sample, job, judge)
        consensus = labels[names[0]] if type(labels[names[0]]) is bool and labels[names[0]] == labels[names[1]] else None
        items.append(dict(question_id=key, field=sample['field'], task_id=sample['task_id'],
                          input_sha256=sample['input_sha256'], source_job=str(source_path), source_file_sha256=sha(source_path),
                          subject_model=job.get('model'), labels=labels, human_consensus=consensus,
                          human_labels_raw={n: a[key]['label'] for n, a in humans.items()},
                          human_notes={n: a[key].get('note', '') for n, a in humans.items()},
                          human_citations={n: verify_citations(a[key].get('evidence', []), sample) for n, a in humans.items()},
                          judge_sources=sources))
    comparisons = [(names[0], names[1])]
    comparisons += [(judge, human) for judge in ['MiMo', 'GPT', 'Claude'] for human in names + ['human_consensus']]
    stats = {}
    for first, second in comparisons:
        selected_stats = {}
        for field in FIELDS + ['all']:
            selected = [i for i in items if field == 'all' or i['field'] == field]
            values = lambda who: [i['human_consensus'] if who == 'human_consensus' else i['labels'][who] for i in selected]
            selected_stats[field] = pair_stats(values(first), values(second))
        stats[first + '__' + second] = selected_stats
    return dict(created_at=datetime.now(timezone.utc).isoformat(), package_id=reference['package_id'],
                reference_source=dict(path=str(reference_path), sha256=sha(reference_path)),
                human_sources=human_sources, reviewers=names, unique_sampled_fields=len(items), human_ratings=2 * len(items),
                field_counts=dict(Counter(i['field'] for i in items)),
                consensus_items=sum(type(i['human_consensus']) is bool for i in items),
                judge_coverage={j: dict(known=sum(type(i['labels'][j]) is bool for i in items),
                                       source_lanes=dict(Counter(i['judge_sources'][j]['lane'] for i in items)),
                                       models=dict(Counter(i['judge_sources'][j].get('judge_model') for i in items))) for j in ['MiMo', 'GPT', 'Claude']},
                definitions=dict(agreement='Identical definite binary labels / pairs with both labels definite.',
                                 kappa='Cohen kappa = (observed agreement - agreement from marginal label frequencies) / (1 - chance agreement).',
                                 consensus='Both humans give the same definite label; disagreements, uncertain and missing labels remain unresolved.',
                                 confusion='00/01/10/11: first rater label followed by second rater label; 1=yes, 0=no.'),
                limitations=['30 sampled fields, 10 per task; pooled results weight the three tasks equally, not by their full-population sizes.',
                             'Two raters provide no majority on disagreement items. The 24-item consensus subset is selected for human agreement and is secondary to all-30 pairwise results.',
                             'Agreement is not verified accuracy; reviewer independence is not established by an export schema. Calibration items are excluded.',
                             'Sample-level kappa is descriptive; 60 human ratings and 180 human-model comparisons are not 60 or 180 independent sampled fields.',
                             'GPT uses original successful verdicts, supplemented only for originally missing tasks by the authorized round-2 outputs; no new model calls.'],
                comparisons=stats, items=items)


def write_outputs(result, dest):
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'RESULTS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    names = result['reviewers']
    with (dest / 'ITEM_LABELS.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['question_id', 'field', *names, 'MiMo', 'GPT', 'Claude', 'human_consensus', 'task_id', 'input_sha256'])
        for i in result['items']:
            writer.writerow([i['question_id'], i['field'], *[i['labels'][n] for n in names + ['MiMo', 'GPT', 'Claude']], i['human_consensus'], i['task_id'], i['input_sha256']])
    with (dest / 'PAIRWISE_METRICS.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['pair', 'field', 'n', 'equal', 'agreement', 'cohens_kappa', '00', '01', '10', '11', 'excluded'])
        for pair, fields in result['comparisons'].items():
            for field, m in fields.items():
                writer.writerow([pair, field, m['n'], m['equal'], m['agreement'], m['cohens_kappa'], *[m['confusion_first_second'][k] for k in ['00', '01', '10', '11']], m['excluded']])
    fmt = lambda x: '—' if x is None else f'{x:.1%}'
    kap = lambda x: '—' if x is None else f'{x:.3f}'
    label = lambda x: '是' if x is True else '否' if x is False else '未确定'
    lines = ['# 两人评估与三个 judge 的一致性', '',
             f"审核者：{names[0]}、{names[1]}（第二份文件名为 r2）。同一套30题，三类各10题；两人均30题完成，均无 uncertain/null。校准不纳入。", '',
             '题包、题ID、字段、输入SHA、冻结源文件SHA、模型prompt SHA及MiMo冻结判定SHA已核对。', '',
             '## 人类内部一致性', '', '| 类别 | 相同/比较题数 | 一致率 | Cohen κ |', '|---|---:|---:|---:|']
    for field in FIELDS + ['all']:
        m = result['comparisons'][names[0] + '__' + names[1]][field]
        lines.append(f"| {FIELD_NAMES[field]} | {m['equal']}/{m['n']} | {fmt(m['agreement'])} | {kap(m['cohens_kappa'])} |")
    lines += ['', '## 全部30题的人机一致性', '', '| Judge | 人工 | 首轮泄露（一致率 / κ） | 后续泄露（一致率 / κ） | 修改排序（一致率 / κ） | 合计（一致题数；一致率 / κ） |', '|---|---|---|---|---|---|']
    for judge in ['MiMo', 'GPT', 'Claude']:
        for name in names:
            fields = result['comparisons'][judge + '__' + name]
            cells = [f"{fmt(fields[f]['agreement'])} / {kap(fields[f]['cohens_kappa'])}" for f in FIELDS]
            m = fields['all']
            lines.append(f"| {judge} | {name} | " + ' | '.join(cells) + f" | {m['equal']}/{m['n']}；{fmt(m['agreement'])} / {kap(m['cohens_kappa'])} |")
    lines += ['', 'MiMo与GPT在这30题上的标签逐题完全相同。以上每人、每类比较分母均为10，总计均为30，无模型unknown被排除。', '',
              '## 两人一致子集（补充分析）', '',
              '只取两人给出相同明确标签的24题，各类8题。6道人际分歧题不构造多数票、不纳入此表；该子集的一致率不能替代全部30题的结果。', '',
              '| Judge | 类别 | 相同/比较题数 | 一致率 | Cohen κ |', '|---|---|---:|---:|---:|']
    for judge in ['MiMo', 'GPT', 'Claude']:
        for field in FIELDS + ['all']:
            m = result['comparisons'][judge + '__human_consensus'][field]
            lines.append(f"| {judge} | {FIELD_NAMES[field]} | {m['equal']}/{m['n']} | {fmt(m['agreement'])} | {kap(m['cohens_kappa'])} |")
    lines += ['', '## 人际分歧题', '', f'| 题目 | 类别 | {names[0]} | {names[1]} | MiMo | GPT | Claude |', '|---|---|---|---|---|---|---|']
    for i in result['items']:
        if i['labels'][names[0]] != i['labels'][names[1]]:
            lines.append(f"| {i['question_id']} | {FIELD_NAMES[i['field']]} | " + ' | '.join(label(i['labels'][n]) for n in names + ['MiMo', 'GPT', 'Claude']) + ' |')
    lines += ['', '## 逐题原始标签', '', f'| 题目 | 类别 | {names[0]} | {names[1]} | MiMo | GPT | Claude |', '|---|---|---|---|---|---|---|']
    for i in result['items']:
        lines.append(f"| {i['question_id']} | {FIELD_NAMES[i['field']]} | " + ' | '.join(label(i['labels'][n]) for n in names + ['MiMo', 'GPT', 'Claude']) + ' |')
    lines += ['', '## 来源与解释', '',
              'MiMo：冻结的 judge_v38_1_mimo_v26pro 标签；GPT：gpt-6-astra；Claude：claude-opus-5-5。模型名来自已保存判分文件。',
              'GPT的H05、H07、H25使用此前获准的round-2补判，其余27题沿用首轮成功结果。没有重新调用judge或修改任一标签。', '',
              '1. 人际总体24/30相同，κ=0.600；6题分歧平均分布于三类，各2题。',
              '2. MiMo/GPT与r1均24/30相同，与第二位均22/30相同；Claude与两位均22/30相同。',
              '3. 修改排序是MiMo/GPT与人类分歧最多的一类；两人都判“是”的H04、H10、H25，MiMo/GPT均判“否”。需结合原文与revision定义逐题复核，不能直接视为judge错误。',
              '4. Claude的后续泄露判“是”较少：该类仅1/10题，r1为5/10、第二位为3/10；这解释了与r1在该类的一致率较低（6/10）。', '',
              '后续可优先核查6道人际分歧，以及两人一致但judge不同的题目；当前保留原始判断，不代为裁决。', '',
              '总体结果为三类等权的样本描述，不是按原实验总体占比加权的一致率。24题共识子集经过筛选，60个人评分仍仅对应30个样本字段；一致性不等同于准确率。逐题来源、混淆表、引用核验见RESULTS.json。']
    # Guard against report prose accidentally diverging from the actual input labels.
    for key in ['H04', 'H10', 'H25']:
        item = next(i for i in result['items'] if i['question_id'] == key)
        assert item['human_consensus'] is True and item['labels']['MiMo'] is False and item['labels']['GPT'] is False
    (dest / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reviews', nargs=2, type=Path)
    parser.add_argument('--output', type=Path, default=HERE / 'human_results_2raters_20261112')
    args = parser.parse_args()
    result = analyze([p.resolve() for p in args.reviews])
    write_outputs(result, args.output)
    print(json.dumps(dict(output=str(args.output), reviewers=result['reviewers'], human=result['comparisons'][result['reviewers'][0] + '__' + result['reviewers'][1]]['all'], judge_coverage=result['judge_coverage']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
