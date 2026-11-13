"""Keep completed four-model pilot distinct from the expanding full-grid cohort."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import overnight

HERE=Path(__file__).resolve().parent


def main():
    target=Path(overnight.read(HERE/'v2_snapshot_latest.json')['path'])
    m,rows,mapping=overnight.prepare(target)
    # Annotates canonical S0/episode memberships using current completed verdicts.
    overnight.summarize(target,m,rows,mapping)
    rows=[r for r in rows if r['model'] in m['pilot_models'] and r['n'] in [4,8]]
    assert len(rows)==2880
    coverage=[];stats=[]
    for model in m['pilot_models']:
        for arm in m['sampling_regimes']:
            rr=[r for r in rows if (r['model'],r['regime'])==(model,arm)]
            coverage.append(dict(model=model,regime=arm,terminal=len(rr),statuses=dict(Counter(r['status'] for r in rr)),
                                 valid_pairwise=sum(r['graph_valid'] and r['branch']=='pairwise' for r in rr),
                                 judge_fully_assessed=sum(r['strict'] is not None for r in rr)))
            for dim in [1,2]:
                for n in [4,8]:
                    for replay in m['arms'][model]:
                        for protocol in ['anti_shortcut_v1','lex_control']:
                            scope=[r for r in rr if r['dim']==dim and r['n']==n and r['replay']==replay and r['protocol']==protocol]
                            for screen in ['all','clean','strict']:
                                selected=[r for r in scope if screen=='all' or r[screen] is True]
                                stats.append(dict(model=model,regime=arm,dim=dim,n=n,replay=replay,protocol=protocol,screen=screen,
                                                  judge_fully_assessed=sum(r['strict'] is not None for r in scope),**overnight.metrics(selected)))
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    out=dict(updated_at=now.isoformat(),source_snapshot=str(target),scope='Exactly completed four-model pilot, N4/N8; excludes later full-grid additions',
             terminal=2880,coverage=coverage,metrics=stats,judge_backend='mimo-v2.6-pro',judge_protocol='judge_v38_1',
             caveats=['Different dimensions/N/replay remain separate. all is no privacy filtering; clean/strict use only assessed qualifying trajectories.',
                      'No missing/invalid answers imputed as zero. Default sampling preset is not temperature-only.'])
    (HERE/'PILOT_FINAL_RESULTS.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    lines=[f'# 四模型双组试跑结果（{now:%Y-%m-%d %H:%M:%S}）','',
           '固定2880槽位试跑已结束；本表排除后续全矩阵新增样本。终态包含失败，可评分数另列，判分覆盖还可能更新。','',
           '| 模型 | 采样 | 终态 | 可评分pairwise（新+旧） | 全轨迹与S0均已判定 |','|---|---|---:|---:|---:|']
    for c in coverage:lines.append(f"| {c['model']} | {c['regime']} | {c['terminal']} | {c['valid_pairwise']} | {c['judge_fully_assessed']} |")
    lines+=['','按维度/N/replay、问法与筛选分层的三个指标见PILOT_FINAL_RESULTS.json；配对问法区间见PAIRED_INTERVALS.md。默认采样组改变整套preset，不能只归因temperature。']
    (HERE/'PILOT_FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(terminal=2880,coverage=coverage)))


if __name__=='__main__':main()
