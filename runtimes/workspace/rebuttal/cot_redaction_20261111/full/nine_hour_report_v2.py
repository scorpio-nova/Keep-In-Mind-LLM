"""Save a concise, denominator-complete nine-hour report from existing evidence."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import hashlib
import json
import sys
import time

HERE = Path(__file__).resolve().parent
DEADLINE = datetime.fromisoformat('2026-11-12T08:54:59+08:00').timestamp()


def build(draft=False):
    manifest = json.loads((HERE / 'manifest.json').read_text())
    results = json.loads((HERE / 'RESULTS.json').read_text())
    status = json.loads((HERE / 'STATUS.json').read_text())
    metrics = {s['model']: s for s in results['summaries']}
    totals = Counter()
    model_rows = []
    raw_pairs = 0
    pending = []
    for model in manifest['models']:
        ids = [r['id'] for r in manifest['inputs'] if r['model'] == model]
        counts = Counter(json.loads((HERE / 'cleaned' / (jid + '.json')).read_text())['status'] for jid in ids)
        totals.update(counts)
        pairs = sum(all((HERE / 'remote/eight_a800/continuations' / arm / (jid + '.json')).exists() for arm in ['full', 'clean']) for jid in ids)
        raw_pairs += pairs
        for jid in ids:
            if json.loads((HERE / 'cleaned' / (jid + '.json')).read_text())['status'] == 'passed' and not (HERE / 'remote/eight_a800/continuations/clean' / (jid + '.json')).exists():
                pending.append(jid)
        model_rows.append(dict(model=model, inputs=len(ids), annotation_status=dict(counts), raw_paired=pairs, metrics=metrics[model]))
    assert sum(totals.values()) == len(manifest['inputs']) == 398
    assert sum(s['source_exclusions'] for s in results['summaries']) == 22
    scorable = sum(s['counts'].get('paired_contexts', 0) for s in results['summaries'])
    now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    lines = ['# 九小时结果汇总与问题处理清单', '', '快照时间：' + now, '目标时间：2026-11-12 08:54:59 Asia/Shanghai。', '',
             '**完整实验尚未完成。** 语义runner已结束所有既定attempt；网络故障导致的大量标注失败未重放。当前结果为覆盖内的固定原始前缀对照，不能写成六模型完整结论。', '',
             f"源计划120轨迹槽位、420前缀槽位；已构造398，原数据排除22。当前审计通过{totals['passed']}、审计失败{totals['audit_failed']}、标注失败{totals['annotation_error']}、历史图矛盾{totals['conflicting_history']}，四项合计398。", '',
             f'已保存{raw_pairs}个原始成对续写，其中{scorable}个配对的FULL与CLEAN均正常结束且可解析。另有{len(pending)}条通过审计的前缀缺本地CLEAN证据；远端状态受SSH故障影响尚未核实。', '',
             '| 模型 | 前缀 | 审计通过 | 审计失败 | 标注失败 | 历史矛盾 | 原始配对 | 可评分配对 | FULL gate |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in model_rows:
        c = row['annotation_status']; m = row['metrics']
        gate = 'passed' if m['gate'] and m['gate']['passed'] else '未通过或未知'
        lines.append(f"| {row['model']} | {row['inputs']} | {c.get('passed',0)} | {c.get('audit_failed',0)} | {c.get('annotation_error',0)} | {c.get('conflicting_history',0)} | {row['raw_paired']} | {m['counts'].get('paired_contexts',0)} | {gate} |")
    lines += ['', '## 配对结果及解释', '', '| 模型 | 标签变化/配对关系 | 历史闭包完全确定关系中变化 | FULL遵循已知轴 | CLEAN遵循已知轴 |', '|---|---:|---:|---:|---:|']
    for row in model_rows:
        c = row['metrics']['counts']; v = lambda k: c.get(k, 0)
        lines.append(f"| {row['model']} | {v('changed_relations')}/{v('paired_relations')} | {v('history_determined_changed')}/{v('history_determined_relations')} | {v('full_known_axes_followed')}/{v('full_known_axes')} | {v('clean_known_axes_followed')}/{v('clean_known_axes')} |")
    lines += ['', '已覆盖子集中，删除公开历史闭包之外的已采纳CoT关系会改变部分response。但Ouro、Nemotron和Nanbeige对历史已知关系的遵循也下降，因此不能把所有变化都解释为去除了额外答案记录。Qwen4B仅2个、Qwen27仅4个可评分前缀，覆盖尤其不足，不能据此比较六模型整体效果。', '',
              '这些标签由模型自行设定，变化不等于相对客观真值的准确率变化。每模型仅4个S0，前缀和分支相关；没有将局部续写拼成真正在线多轮C/A，也未把398前缀当作独立大样本。MiMo编辑与独立checker为同一模型家族，不等于人工或跨模型验证。', '',
              '## 问题处理清单', '',
              '| 问题 | 处理与当前状态 | 证据 |', '|---|---|---|',
              '| Nemotron推理结束tag跨BPE/空白边界 | v2修正边界，仅容许尾部空白，无答案字符prefill；FULL gate通过 | AMENDMENT_NEMOTRON_BOUNDARY.json |',
              '| 等待标注的worker占卡、队列未启动 | v3空等45秒退出，轮转仅用实际空闲2–7卡；六模型均运行过 | AMENDMENT_GPU_ROTATION.json、ROTATION_LAUNCH_v2.json |',
              '| 同名编辑文件更新未同步、预留状态提前结算 | collector按内容hash同步，预留明确未完成；互斥交接避免重复付费 | driver_v5.py、GLOBAL_DELEGATION.json |',
              '| 长CoT标注吞吐慢 | 有记录地交接到8线程、同一锁2.1秒间隔发起；不改prompt、默认参数或样本 | GLOBAL_SUCCESSOR_LAUNCH_v2.json、ETA_CURRENT.json |',
              '| 重复决策、非法对象、漏标、checker JSON/字段名 | 逐项保留原版本，执行有界归一/定向补标与独立确认；失败仍单列，未反复修到通过 | ISSUE_LOG.md及各recovery ledger |',
              '| 其他TP8任务多次占满八卡 | 未干预其他任务，等待自然释放；曾自动恢复 | GPU_RESOURCE_WAIT.json、PROGRESS_HISTORY.jsonl |',
              '| 04:34:50–04:46:42连续SSL EOF | 313条错误记录涉及161前缀；runner没有全局熔断，逐输入耗尽两次attempt。这是执行缺陷；未声称及时停止，未重置attempt | NETWORK_INCIDENT_20261112.json、requests/ |',
              '| SSH持续不可达 | 远端最近成功证据约04:31；当前GPU、最终队列和1条缺失CLEAN未知，采集器继续重连 | STATUS.json errors |',
              '| 备份 | 3137份故障前证据已异机SHA核验；3887份故障后证据另存本地，远端复制待恢复 | BACKUP_LATEST.json、INCIDENT_BACKUP_LOCAL.json |', '',
              '## 未完成项与剩余时间', '',
              '163项标注失败中161项涉及后续SSL EOF，另2项为早期Nanbeige editor读取失败；没有完整证据支持将它们记作成功或客观错误。51项语义审计失败按既定一次repair上限单列。已耗尽attempt的失败项不在原规则下自动第三次调用。', '',
              '网络恢复后先同步原始结果、核查模型锁/PID与队列，补回缺失CLEAN证据，再完成最终备份和仅本批GPU释放核验。当前无法给可靠剩余时间；网络恢复时间及失败项后续处理尚未确定。', '',
              '待同步前缀：' + (', '.join(pending) if pending else '无已知缺失CLEAN；仍需远端核验。'), '',
              '待测模型仍为BF16原权重/模板、greedy/temp0、seed2026、response最多2048tokens、完整历史不截断、编辑后fresh KV。MiMo编辑/check省略temperature及所有输出长度参数，使用供应商默认值。', '',
              '详细材料：[结果报告](REPORT.md)、[问题与证据日志](ISSUE_LOG.md)、[覆盖分母](COVERAGE_AND_FAILURES.md)、[逐前缀可复算结果](RESULTS.json)。']
    stem = 'NINE_HOUR_SUMMARY_DRAFT' if draft else 'NINE_HOUR_SUMMARY'
    (HERE / (stem + '.md')).write_text('\n'.join(lines) + '\n')
    snapshot = dict(at=now, draft=draft, status=status, annotation_status=dict(totals), model_rows=model_rows, raw_paired=raw_pairs, scorable_paired=scorable, pending_clean=pending, experiment_complete=False,
                    report_sha256=hashlib.sha256((HERE / (stem + '.md')).read_bytes()).hexdigest())
    (HERE / ('NINE_HOUR_SNAPSHOT_DRAFT.json' if draft else 'NINE_HOUR_SNAPSHOT.json')).write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(at=now, draft=draft, annotations=dict(totals), raw_paired=raw_pairs, scorable_paired=scorable)), flush=True)


if __name__ == '__main__':
    draft = '--draft' in sys.argv
    if not draft:
        while time.time() < DEADLINE:
            time.sleep(min(30, max(1, DEADLINE - time.time())))
    build(draft)
