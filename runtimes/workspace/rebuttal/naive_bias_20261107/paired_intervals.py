"""Matched orientation effects with whole-S0 cluster bootstrap, no API calls."""
from collections import defaultdict
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import random
import sys
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import overnight


def interval(values):
    values=sorted(values)
    return [values[int((len(values)-1)*q)] for q in [.025,.975]] if values else None


def main():
    target=Path(overnight.read(HERE/'v2_snapshot_latest.json')['path'])
    manifest,rows,mapping=overnight.prepare(target)
    overnight.summarize(target,manifest,rows,mapping)
    groups=defaultdict(dict)
    for row in rows:
        if row['n']<=2 or not row['graph_valid'] or row['protocol'] not in ['anti_shortcut_v1','lex_control']:continue
        key=(row['model'],row['regime'],row['dim'],row['n'],str(row['replay']))
        groups[key][(row['unit'],row['order'],row['protocol'])]=row
    output=[]
    rng=random.Random(20261108)
    for key,data in sorted(groups.items()):
        clusters=defaultdict(list)
        for unit,order,protocol in data:
            if protocol!='anti_shortcut_v1':continue
            anti=data[(unit,order,protocol)];lex=data.get((unit,order,'lex_control'))
            if lex is None:continue
            assert anti['s0_sha256']==lex['s0_sha256']
            clusters[unit].append((int(anti['consistent'])-int(lex['consistent']),int(bool(anti['success']))-int(bool(lex['success']))))
        names=sorted(clusters)
        if not names:continue
        all_values=[v for c in clusters.values() for v in c]
        observed=[sum(v[i] for v in all_values)/len(all_values) for i in [0,1]]
        boot=[[],[]]
        if len(names)>=2:
            for _ in range(2000):
                chosen=[rng.choice(names) for _ in names]
                values=[v for name in chosen for v in clusters[name]]
                for i in [0,1]:boot[i].append(sum(v[i] for v in values)/len(values))
        output.append(dict(model=key[0],regime=key[1],dim=key[2],n=key[3],replay=key[4],matched_trajectories=len(all_values),
                           independent_s0_clusters=len(names),raw_C_difference_anti_minus_lex=observed[0],raw_C_cluster95=interval(boot[0]),
                           effective_C_difference_anti_minus_lex=observed[1],effective_C_cluster95=interval(boot[1])))
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    report=dict(updated_at=now.isoformat(),snapshot=str(target),bootstrap_seed=20261108,replicates=2000,
                selection='Both orientation endpoints graph-valid, no privacy filtering. Whole S0 cluster resampling within model/regime/dimension/N/replay.',
                caveats=['Interim and matched-subset estimates; graph-valid conditioning can differ by orientation.',
                         'At most 8 planned S0 clusters per pilot stratum; few-cluster intervals are descriptive and not a confirmatory significance test.',
                         'A matching interval excluding zero alone is not a multiple-comparison-adjusted claim. Missing or failed endpoints are not imputed.'],results=output)
    overnight.atomic(HERE/'PAIRED_INTERVALS.json',report)
    lines=[f'# 同S0问法对照区间（{now:%Y-%m-%d %H:%M:%S}）','',
           '按模型、采样组、维度、N和replay分别比较；只纳入新旧问法均可评分的配对。区间将整个S0连同全部顺序一起重采样，不把pair或轨迹当独立样本。当前为中期描述，最多每层8个S0，不能仅凭区间声称显著。','',
           '| 模型 | 采样 | 维度/N/replay | 配对轨迹 / S0 | C有效差（新−旧） | S0 bootstrap 95%区间 |','|---|---|---|---:|---:|---|']
    for r in output:
        ci=r['effective_C_cluster95'];display='不足2个S0' if ci is None else f'{ci[0]*100:.1f}～{ci[1]*100:.1f}个百分点'
        lines.append(f"| {r['model']} | {r['regime']} | {r['dim']}D/{r['n']}/{r['replay']} | {r['matched_trajectories']} / {r['independent_s0_clusters']} | {r['effective_C_difference_anti_minus_lex']*100:.1f}个百分点 | {display} |")
    (HERE/'PAIRED_INTERVALS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(strata=len(output),snapshot=str(target))))


if __name__=='__main__':main()
