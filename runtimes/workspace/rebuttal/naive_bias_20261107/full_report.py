"""Annotate full-grid coverage without changing frozen judge execution sources."""
from datetime import datetime
from collections import Counter
import json
from pathlib import Path
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent


def main():
    path=HERE/'INITIAL_RESULTS.json';r=json.loads(path.read_text());target=Path(r['snapshot']);m=json.loads((target/'manifest.json').read_text())
    lines=[f'# 初步结果（{datetime.now(ZoneInfo("Asia/Shanghai")):%Y-%m-%d %H:%M:%S}，北京时间）','',
           '四模型双组试跑2880槽位已完成并核验。当前继续运行冻结的全矩阵候选队列，原截止不变；以下为累计覆盖，包含试跑，终态不等于可评分，也不代表全部已完成。','',
           '| 模型 | 采样组 | 已结束S0/144 | 终态/全计划 | 其中试跑终态/试跑计划 | 完整但格式无效 | 循环终态 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for c in r['coverage']:
        name=c['model'];arm=c['regime'];planned=sum(len([b for b in u['branches'] if b['protocol']!='lex_control' or name in m['pilot_models']])*len(m['arms'][name]) for u in m['units'])
        pilot=0
        file=target/arm/'results'/name/'episodes.jsonl'
        if name in m['pilot_models'] and file.exists():
            pilot=len({x['episode_id'] for x in map(json.loads,file.read_text().splitlines()) if x['meta']['n_objects'] in [4,8]})
        c.update(planned_full=planned,pilot_terminal=pilot)
        lines.append(f"| {name} | {arm} | {c['terminal_units']}/144 | {c['terminal']}/{planned} | {pilot}/{c['planned_pilot']} | {c['complete_but_invalid']} | {c['statuses'].get('output_dead_loop',0)} |")
    r['phase']='full_grid_running';r['full_candidate_slots']=m['total_sequences'];r['full_terminal_slots']=sum(c['terminal'] for c in r['coverage'])
    totals=Counter()
    for c in r['coverage']:totals.update(c['statuses'])
    r['terminal_status_totals']=dict(totals)
    r['unrecorded_slots']=m['total_sequences']-r['full_terminal_slots']
    r['valid_pairwise_total']=sum(c['pairwise_valid'] for c in r['coverage'])
    r['complete_but_invalid_total']=sum(c['complete_but_invalid'] for c in r['coverage'])
    lines+=['',f"累计终态 {r['full_terminal_slots']}/{m['total_sequences']}；其余 {r['unrecorded_slots']} 为进行中或未启动，不算模型失败。新旧问法合计可解析pairwise {r['valid_pairwise_total']} 条；完整但格式无效 {r['complete_but_invalid_total']} 条。",
            '', '终态分类：'+ '；'.join(f'{k}: {v}' for k,v in sorted(totals.items()))+'。initialization_failed包含共享S0失败传播，不能逐分支计为独立循环。',
            '', '尚未完成：其余全矩阵生成、未启动模型/采样臂、judge unknown及32K输出预算恢复、最终privacy分层比较与全量备份核验。逐槽位清单见REMAINING_INVENTORY.json。']
    network=HERE/'REMOTE_CONNECTIVITY.json'
    if network.exists():
        status=json.loads(network.read_text())
        r['remote_connectivity']=status
        if status.get('remote_connectivity')=='unreachable':
            lines+=['', '远端连接异常：SSH与端口检查超时，当前GPU状态无法核验。生成统计来自最后已校验快照；本地judge继续，连接失败不计模型失败。详见REMOTE_CONNECTIVITY.json。']
    path.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    old=(HERE/'INITIAL_RESULTS.md').read_text();marker='三个约定指标'
    if marker in old:lines+=['',old[old.index(marker):]]
    (HERE/'INITIAL_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
