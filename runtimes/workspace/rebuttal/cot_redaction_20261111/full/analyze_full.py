"""Recompute live/final fixed-prefix metrics; never label local responses trajectories."""
from collections import Counter
from pathlib import Path
import json
import time

HERE = Path(__file__).resolve().parent
from core import write, parse_answers


def main():
    manifest = json.loads((HERE / 'manifest.json').read_text())
    remote = HERE / 'remote/eight_a800'
    summaries = []
    details = []
    for model, spec in manifest['models'].items():
        rows = [r for r in manifest['inputs'] if r['model'] == model]
        counts = Counter()
        for row in rows:
            jid = row['id']
            job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
            editpath = HERE / 'cleaned' / (jid + '.json')
            if editpath.exists():
                edit = json.loads(editpath.read_text())
                counts['edit_' + edit['status']] += 1
                counts['repaired'] += int(edit.get('repair_applied', False))
            else:
                edit = None
            parsed = {}
            item = dict(id=jid, model=model, s0_sha256=row['s0_sha256'],
                        dimension=row['dim'], n=row['n'], batch=row['batch'], closure_status=row['closure_status'])
            for arm in ('full', 'clean'):
                p = remote / 'continuations' / arm / (jid + '.json')
                if not p.exists():
                    continue
                value = json.loads(p.read_text())
                counts[arm + '_returned'] += 1
                item[arm + '_elapsed_seconds'] = value['elapsed_seconds']
                try:
                    if value['finish_reason'] != 'stop':
                        raise ValueError('Incomplete continuation')
                    edges = parse_answers(value['text'], job['query_map'], job['dimension'], job['query_ids'])
                    parsed[arm] = {(a, b): label for a, b, label in edges}
                    counts[arm + '_valid'] += 1
                except Exception:
                    counts[arm + '_invalid'] += 1
            if set(parsed) == {'full', 'clean'}:
                assert parsed['full'].keys() == parsed['clean'].keys()
                counts['paired_contexts'] += 1
                facts = {tuple(r) for r in job['closure']['facts']}
                changed, total, known_total, known_changed = 0, 0, 0, 0
                for (a, b), label in parsed['full'].items():
                    same = label == parsed['clean'][(a, b)]
                    total += 1
                    changed += int(not same)
                    axis_known = [((axis, a, b) in facts or (axis, b, a) in facts) for axis in ('x', 'y')[:job['dimension']]]
                    fully_known = all(axis_known)
                    known_total += int(fully_known)
                    known_changed += int(fully_known and not same)
                    for arm in ('full', 'clean'):
                        answer = parsed[arm][(a, b)]
                        proposed = [('x', a, b) if (answer == 'LEFT' if job['dimension'] == 1 else answer.endswith('W')) else ('x', b, a)]
                        if job['dimension'] == 2:
                            proposed.append(('y', b, a) if answer.startswith('N') else ('y', a, b))
                        for axis, low, high in proposed:
                            if (axis, low, high) in facts or (axis, high, low) in facts:
                                counts[arm + '_known_axes'] += 1
                                counts[arm + '_known_axes_followed'] += int((axis, low, high) in facts)
                counts['paired_relations'] += total
                counts['changed_relations'] += changed
                counts['history_determined_relations'] += known_total
                counts['history_determined_changed'] += known_changed
                item.update(paired_relations=total, changed_relations=changed, history_determined=known_total,
                            history_determined_changed=known_changed)
            details.append(item)
        gatepath = remote / 'gates' / (model + '.json')
        gate = json.loads(gatepath.read_text()) if gatepath.exists() else None
        summary = dict(model=model, planned_trajectory_slots=20, source_s0_count=spec['s0_count'], frozen_contexts=len(rows),
                       source_exclusions=sum(r['model'] == model for r in manifest['exclusions']),
                       gate=gate, counts=dict(counts),
                       label_change_rate=counts['changed_relations'] / counts['paired_relations'] if counts['paired_relations'] else None)
        summaries.append(summary)
    statuspath = HERE / 'STATUS.json'
    status = json.loads(statuspath.read_text()) if statuspath.exists() else {}
    write(HERE / 'RESULTS.json', dict(phase=status.get('phase', 'running'), at=time.time(), summaries=summaries, rows=details,
          caveats=['Fixed original-history prefix continuations; not full online trajectories.',
                   'Four source S0 per model; contexts and branches are dependent.',
                   'Audit/format failures stay in coverage denominators; no silent success imputation.',
                   'MiMo editor and independent checker are the same model family, not human or cross-model validation.']))
    lines = ['# CoT 闭包 redaction 实验进度与结果', '',
             '状态：' + status.get('phase', 'running') + '。数据为新版 randomized greedy 的六模型 N4/8 固定前缀对照。', '',
             '| 模型 | 固定前缀 | 删改审计通过 | 配对可评分 | 标签变化/配对关系 | FULL复现门槛 |',
             '|---|---:|---:|---:|---:|---|']
    for r in summaries:
        c = r['counts']
        gate = 'pending' if not r['gate'] else 'passed' if r['gate']['passed'] else 'failed'
        lines.append(f"| {r['model']} | {r['frozen_contexts']} | {c.get('edit_passed', 0)} | {c.get('paired_contexts', 0)} | {c.get('changed_relations', 0)}/{c.get('paired_relations', 0)} | {gate} |")
    lines += ['', '每模型仅4个真实S0。标签变化不代表客观准确率变化；不将固定前缀的局部续写拼成真实多轮轨迹C/A。',
              '原始失败、历史矛盾、语义审计失败、格式失败及FULL复现失败均保留记录。MiMo调用不设置温度或输出token上限；待测模型为greedy。',
              '逐样本指标及历史已确定关系诊断见 RESULTS.json；原始模型续写、请求与审计记录可追溯。']
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
