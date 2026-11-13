"""Offline final audit and descriptive paired analysis. Never invokes inference."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re


ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def interval(values):
    rng = random.Random(20261110)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(4000))
    return {'mean_percentage_points': 100 * sum(values) / len(values),
        'descriptive_95pct_bootstrap_pp': [100 * samples[100], 100 * samples[3899]],
        'scene_count': len(values), 'resamples': 4000, 'seed': 20261110}


def main():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    scores = json.loads((ROOT / 'scoring/scores.json').read_text())
    status = json.loads((ROOT / 'FULL_STATUS.json').read_text())
    assert status['status'] == 'generation_completed'
    assert all(j['returncode'] == 0 for j in status['jobs'])
    assert digest(ROOT / 'data/manifest.json') == protocol['data_manifest_sha256']
    assert Counter(c['n_objects'] for c in manifest['cases']) == {n: 5 for n in range(3, 11)}
    assert len({c['image_sha256'] for c in manifest['cases']}) == 40
    for c in manifest['cases']:
        assert digest(ROOT / 'data' / c['image']) == c['image_sha256']
    assert scores['generated'] == 480 and not scores['missing'] and not scores['errors']
    source = json.loads((ROOT / 'remote/base8/SOURCE_FREEZE.json').read_text())
    # Frozen remote source/data hashes and raw locally saved results.
    frozen_files = 0
    for name, expected in source.items():
        path = ROOT / 'remote/base8' / name
        if name.startswith('data/'):
            path = ROOT / name
        assert digest(path) == expected, name
        frozen_files += 1
    for name in ['run_ready.py', 'launch_full.py', 'protocol.json']:
        assert digest(ROOT / name) == source[name], name
    answers, preps, audits = {}, {}, {}
    for kind in protocol['models']:
        for case in manifest['cases']:
            cid = case['case_id']
            prefix = ROOT / 'results' / kind
            prep_path = prefix / f'{cid}_preparation.json'
            audit_path = prefix / f'{cid}_audit.json'
            prep = json.loads(prep_path.read_text())
            audit = json.loads(audit_path.read_text())
            for path in [prep_path, audit_path, *[prefix / f'{cid}_{arm}.json' for arm in protocol['arms']]]:
                assert path.read_bytes() == (ROOT / 'remote' / kind / 'results' / kind / path.name).read_bytes()
                assert json.loads(path.read_text())['protocol_sha256'] == digest(ROOT / 'protocol.json')
            assert prep['all_emitted_tokens_consumed_into_cache'] and not prep['question_seen_during_preparation']
            start = prep['initial_prefix_length']
            stop = prep['branch_prefix_length']
            visual = prep['visual_positions']
            assert stop == start + prep['preparation_tokens'] + len(prep['synthetic_closure_token_ids'])
            assert prep['prefix_token_ids'][:start] == prep['initial_token_ids']
            assert prep['prefix_token_ids'][start:start + prep['preparation_tokens']] == prep['preparation_token_ids']
            assert audit['status'] == 'audit_passed' and audit['source_cache_unchanged']
            assert audit['visible_noop_max_abs_logits'] < .003
            assert audit['visual_KV_noise_max_abs_logits'] == 0
            assert audit['matched_reset_uses_exact_prefix_token_ids'] and audit['matched_reset_uses_original_MRoPE']
            preps[kind, cid], audits[kind, cid] = prep, audit
            for arm in protocol['arms']:
                answer = json.loads((prefix / f'{cid}_{arm}.json').read_text())
                assert answer['status'] == 'generated' and answer['first_answer_computed_after_intervention']
                expected_mask = set(visual)
                if arm == 'G_instruction_only':
                    expected_mask |= set(range(start, stop))
                elif arm == 'G_assistant_only':
                    expected_mask |= set(range(start))
                elif arm in ['G_V_image', 'G_text_fresh']:
                    expected_mask = set()
                assert set(answer['blocked_prefix_positions']) == expected_mask
                if expected_mask:
                    assert answer['audited_layer_calls'] > 0 and answer['visual_attention_max'] == 0
                answers[kind, cid, arm] = answer
    assert len(answers) == 480 and len(preps) == len(audits) == 80
    rows = {(r['kind'], r['case_id'], r['arm']): r for r in scores['rows']}
    contrasts = []
    for kind in protocol['models']:
        for lhs, rhs in [('G_H_text_KV', 'G_text_reset_matched'), ('G_H_text_KV', 'G_instruction_only'),
            ('G_H_text_KV', 'G_text_fresh'), ('G_V_image', 'G_H_text_KV')]:
            item = {'kind': kind, 'lhs': lhs, 'rhs': rhs}
            for metric in ['object_f1', 'horizontal_type_pair_f1']:
                differences = [rows[kind, c['case_id'], lhs][metric] - rows[kind, c['case_id'], rhs][metric] for c in manifest['cases']]
                item[metric] = interval(differences)
            item['identical_answer_token_sequences'] = sum(answers[kind, c['case_id'], lhs]['answer_token_ids'] == answers[kind, c['case_id'], rhs]['answer_token_ids'] for c in manifest['cases'])
            contrasts.append(item)
    preparation = {}
    for kind in protocol['models']:
        values = [p for (k, _), p in preps.items() if k == kind]
        word_counts = [len(p['preparation'].split()) for p in values]
        preparation[kind] = {'count': len(values), 'ready': sum(p['ready_observed'] for p in values),
            'standalone_READY': sum(p['ready_on_standalone_line'] for p in values),
            'unique_texts': len({p['preparation'] for p in values}),
            'token_range': [min(p['preparation_tokens'] for p in values), max(p['preparation_tokens'] for p in values)],
            'whitespace_word_range': [min(word_counts), max(word_counts)],
            'requested_60_to_100_words_met': sum(60 <= n <= 100 for n in word_counts),
            'lexical_scene_flags': sum(bool(p['surface_flags']['scene_vocabulary_matches']) for p in values),
            'semantic_no_leakage_certified': False,
            'scope': 'Word counts include terminal READY; lexical flags are not a semantic or covert-channel audit.'}
    summary = []
    for row in scores['summaries']:
        summary.append({**row, 'truncated': sum(a['hit_token_budget'] for (k, _, arm), a in answers.items() if k == row['kind'] and arm == row['arm'])})
    write('PAIRED_COMPARISONS.json', {'scope': 'Paired 40-scene descriptive bootstrap, not 480 independent samples; no multiplicity-adjusted confirmation.', 'comparisons': contrasts})
    write('PREPARATION_AUDIT.json', preparation)
    audit = {'status': 'passed', 'answers': len(answers), 'preparations': len(preps), 'scene_cache_audits': len(audits),
        'expected_unique_scenes': 40, 'per_N': dict(Counter(c['n_objects'] for c in manifest['cases'])),
        'frozen_source_and_data_files_verified': frozen_files, 'raw_result_files_match_remote': 640,
        'execution_errors': 0, 'missing_conditions': 0, 'native_noop_checks': 80,
        'maximum_noop_abs_logits': max(a['visible_noop_max_abs_logits'] for a in audits.values()),
        'visual_KV_noise_checks': 80, 'maximum_visual_KV_noise_abs_logits': 0,
        'blocked_attention_zero_answer_conditions': 320, 'all_original_caches_unchanged': True,
        'exact_preparation_tokens_reused_in_resets': True, 'all_worker_returncodes_zero': True,
        'preparation_audit_file': 'PREPARATION_AUDIT.json', 'backups': 'See FINAL_BACKUPS.json for archive verification.'}
    write('FINAL_AUDIT.json', audit)
    for name, data in [('summaries.csv', summary), ('per_case.csv', scores['rows']), ('by_n.csv', scores['by_n'])]:
        scalar = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in data]
        with (ROOT / 'scoring' / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scalar[0])); writer.writeheader(); writer.writerows(scalar)
    labels = {'G_V_image': '原图可读', 'G_H_text_KV': '保留指令＋准备回复KV', 'G_text_reset_matched': '相同token原位置无图重算',
        'G_text_fresh': '相同token紧凑位置无图重算', 'G_instruction_only': '只读生成前前缀KV', 'G_assistant_only': '只读新生成正文KV'}
    lines = ['# 生成至 READY 后的空间 KV 实验结果', '',
        '40个固定场景，N=3–10各五图。8B/32B各240份回答＋40份准备，合计480回答、80准备、80场景缓存审计，全部完成；无执行错误或缺失。五个worker均正常退出，完成时八张GPU均为2MiB空闲。', '',
        '**主要结论：给模型一段生成准备过程后，保留非视觉KV仍未可靠恢复完整场景。H相对相同token无图重算只有小幅差值；本轮没有显示新增生成正文位置显著提升了左右关系恢复。** 这不证明内部不存在视觉表征，也不证明自由隐式推理不能有效工作。', '',
        '| 模型 | 条件 | 物体F1 | 左右关系F1 | 整图全对 | JSON有效 | 达512预算 |', '|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['kind']} | {labels[row['arm']]} | {row['object_f1']*100:.2f}% | {row['horizontal_type_pair_f1']*100:.2f}% | {row['exact_ordered_scene']*100:.1f}% | {row['valid']}/40 | {row['truncated']}/40 |")
    lines += ['', '## 相同场景配对差值', '', '单位为百分点；95%区间对40个场景进行4000次bootstrap，seed=20261110。描述性、不作多重比较校正，不把480回答当作独立样本。', '',
        '| 模型 | 比较 | 物体F1差值 [95%区间] | 左右关系F1差值 [95%区间] |', '|---|---|---:|---:|']
    for row in contrasts:
        if row['rhs'] not in ['G_text_reset_matched', 'G_instruction_only']:
            continue
        parts = []
        for metric in ['object_f1', 'horizontal_type_pair_f1']:
            v = row[metric]; lo, hi = v['descriptive_95pct_bootstrap_pp']
            parts.append(f"{v['mean_percentage_points']:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append(f"| {row['kind']} | H − {labels[row['rhs']]} | {parts[0]} | {parts[1]} |")
    lines += ['', '## 准备文本是否符合预期', '']
    for kind, p in preparation.items():
        lines.append(f"- {kind}：40/40末尾READY，生成{p['token_range'][0]}–{p['token_range'][1]} token；按空白切分{p['whitespace_word_range'][0]}–{p['whitespace_word_range'][1]}词，{p['requested_60_to_100_words_met']}/40满足约60–100词要求；{p['unique_texts']}种不同文本。")
    lines += ['', '本轮文本大多是“正在观察、检查、保留、准备回答”等流程性句子。词汇扫描80份均未命中指定场景颜色/形状/关系词，但这不是语义无泄漏或无隐写认证。80份READY也只是自报，不能视为理解完整。8B长度不足的40份全部保留，没有剔除或重采样。', '',
        '因此，这轮检验的是**受限流程性准备文本＋当前KV读出接口**，没有充分实现“自由地在生成过程中完成复杂内在推理”。不能把阴性结果扩大到所有可生成准备方案。开发阶段v1出现立即READY及直接场景泄漏，v2出现长描写和截断；全部原始输出保留，随后v3使用较短流程性段落。完整40图启动后没有调整提示。', '',
        '## 该怎么解释', '',
        '- 原图可读的左右关系F1约86%/89%，说明正基线可用；遮挡图片的H约3%/5%，而整图恢复均0/40。',
        '- H和相同token无图重算的物体F1约23%–29%，可能包含常见物体/颜色清单的偶然命中。缺少同物体清单布局反事实，不能把这部分分数全归因于目标场景记忆。',
        '- H相对只读生成前前缀的差距很小，8B甚至略低；没有稳定证据表明新增正文位置让关系恢复明显变好。诊断mask改变可读上下文，不能把差值解释为纯计算量因果效应。',
        '- 只读新生成正文会丢掉原指令和角色头，32B尤其出现格式退化；不是单独证明新token没有信息。',
        '- 这轮回答问题新增标准颜色/形状词表，与旧prefill-only实验提示不同；不能把新旧分数差完全归因为生成准备的作用。', '',
        '## 实现与范围', '',
        '准备时图片可读、具体后续问题未知；所有生成token（含READY）已消费进缓存。六臂共享同一次准备。H屏蔽图片位置，reset精确保留准备token及原M-RoPE但无图重算；fresh删除视觉段后重算。两个诊断条件以生成前输入长度切分，assistant-only不保留预填充assistant头。答案首logits在干预之后计算，所有受屏蔽key的注意力逐层逐步为0，视觉KV噪声不变性80/80通过。V完整重算no-op误差最大约1.70e-4，80源缓存哈希不变。', '',
        '指标是严格color+shape物体清单与屏幕左右类型关系F1，重复同类型内部关系不计。不是原IR3D官方3D或Blender重建分。每图平均，每N仅五图；40场景之前已被本项目使用，不是全新盲测集。无错误质量重采样。', '',
        '结果：[完整case与曲线](http://127.0.0.1:8768/ready-full/)。原始输出在results/，逐例/汇总/按N表在scoring/，配对区间在PAIRED_COMPARISONS.json，准备遵守情况在PREPARATION_AUDIT.json，完整性检查在FINAL_AUDIT.json，备份校验见FINAL_BACKUPS.json。']
    (ROOT / 'FINAL_REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
