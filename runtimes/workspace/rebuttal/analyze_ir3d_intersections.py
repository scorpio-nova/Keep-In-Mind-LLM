"""Compare frozen scene scores on explicit common scene sets; no inference calls."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

ARMS = ['G2_note', 'G3_image', 'G4_image_note']
NAMES = dict(G2_note='描述后去图', G3_image='直接看图', G4_image_note='描述＋原图')
SEED = 20261110


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(values):
    if not values:
        return None
    rng = random.Random(SEED)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    def quantile(q):
        x = (len(samples)-1)*q
        i = int(x)
        return samples[i]+(samples[min(i+1, len(samples)-1)]-samples[i])*(x-i)
    return [quantile(.025), quantile(.975)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    args = ap.parse_args()
    root = args.data_root.resolve()
    score_path = root/'spatial_scoring_v1_20261108/scores.json'
    manifest_path = root/'manifest.json'
    score_sha = digest(score_path)
    scores = json.loads(score_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    cases = {c['case_id']: c for c in manifest['cases']}
    runs = scores['runs']
    indices = {rid:{(r['case_id'],r['arm']):r for r in run['results']} for rid,run in runs.items()}
    valid = {rid:{arm:{r['case_id'] for r in run['results'] if r['arm']==arm and r['state']=='scored'} for arm in ARMS} for rid,run in runs.items()}
    def common(run_ids, arms=ARMS):
        return sorted(set.intersection(*(valid[rid][a] for rid in run_ids for a in arms))) if run_ids else []
    def describe(ids):
        return dict(n=len(ids), case_ids=ids, by_n={str(n):sum(cases[i]['n_objects']==n for i in ids) for n in sorted({c['n_objects'] for c in cases.values()})})
    def row(rid, ids):
        summary = {}
        for arm in ARMS:
            selected = [indices[rid][i,arm] for i in ids]
            summary[arm] = dict(n=len(ids), **{
                metric:statistics.mean(r[metric] for r in selected if r.get(metric) is not None) if any(r.get(metric) is not None for r in selected) else None
                for metric in ['relation_f1','left_right_f1','front_behind_f1','object_f1','position_mean_pixels']})
        contrasts = {}
        for lhs,rhs in [('G3_image','G2_note'),('G4_image_note','G3_image'),('G4_image_note','G2_note')]:
            differences = [indices[rid][i,lhs]['relation_f1']-indices[rid][i,rhs]['relation_f1'] for i in ids]
            base = summary[rhs]['relation_f1']
            delta = statistics.mean(differences) if differences else None
            contrasts[lhs+' minus '+rhs] = dict(n=len(ids), delta_pp=delta, descriptive_95pct_interval_pp=bootstrap(differences),
                                              relative_change_percent=100*delta/base if base else None)
        return dict(run_id=rid, label=runs[rid]['label'], summaries=summary, paired_contrasts=contrasts)
    by_model = {rid:dict(**describe(common([rid])),**row(rid,common([rid]))) for rid in runs}
    primary = [r for r in ['gemini-4-argon','gpt-6-astra','gpt-6-astra-high','claude-opus-5-5','sqz-qwen3-6-35b-a3b','sqz-qwen3-6-27b'] if r in runs]
    presets = [dict(id='all_settings',label='全部原始与补跑设置',run_ids=list(runs)),
               dict(id='primary_original',label='六个原始主要设置',run_ids=primary),
               dict(id='four_api',label='四个强 API 设置（含 GPT high）',run_ids=[r for r in ['gemini-4-argon','gpt-6-astra','gpt-6-astra-high','claude-opus-5-5'] if r in runs]),
               dict(id='three_api',label='三个 API 设置（不含 GPT high）',run_ids=[r for r in ['gemini-4-argon','gpt-6-astra','claude-opus-5-5'] if r in runs])]
    if len(cases)==6:
        presets.append(dict(id='latest_completed',label='主要模型＋最新补跑接口（含 DeepSeek）',run_ids=[r for r in ['gemini-4-argon','gpt-6-astra','gpt-6-astra-high','claude-opus-5-5','sqz-qwen3-6-35b-a3b','sqz-qwen3-6-27b-channel-completion-20261110','glm-5.3-flash-completion-20261110','deepseek-v4.1-flash-completion-20261110'] if r in runs]))
    groups = {}
    for preset in presets:
        ids = common(preset['run_ids'])
        groups[preset['id']] = dict(**preset,**describe(ids),rows=[row(rid,ids) for rid in preset['run_ids']])
    pairwise = []
    for i,one in enumerate(runs):
        for two in list(runs)[i+1:]:
            ids = common([one,two])
            deltas = {}
            for arm in ARMS:
                differences = [indices[two][c,arm]['relation_f1']-indices[one][c,arm]['relation_f1'] for c in ids]
                deltas[arm] = dict(n=len(ids),delta_pp=statistics.mean(differences) if differences else None, descriptive_95pct_interval_pp=bootstrap(differences))
            pairwise.append(dict(one=one,two=two,**describe(ids),two_minus_one=deltas))
    payload = dict(version='ir3d-common-scenes-v1-20261110', data_root=str(root), dataset_scenes=len(cases),
                   source_scores_sha256=score_sha, data_manifest_sha256=digest(manifest_path),
                   selection_rule='Intersection of state==scored (valid scene JSON) across chosen runs and all three arms; not selected by numeric scores.',
                   limitations=['Conditional on joint successful output; not full-set accuracy or robustness.',
                                'Same scene set removes scene-composition confounding, not differences in prompt, budget, model channel, or sampling.',
                                'Per-model intersections differ across models and must not be directly ranked.',
                                'Groups are exploratory, explicitly named; do not pick a subset because of favorable score.',
                                'Paired bootstrap is descriptive, 2000 resamples of scenes, seed20261110, no multiple-comparison adjustment.',
                                'No regeneration, imputation, alias changes, or re-matching. All original scores preserved.'],
                   by_model=by_model, groups=groups, pairwise_models=pairwise)
    out = root/'intersection_analysis_20261110'
    out.mkdir(exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    columns=['scope','group','run_id','label','n','arm','relation_f1','left_right_f1','front_behind_f1','object_f1','position_mean_pixels']
    with (out/'summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for rid,data in by_model.items():
            for arm,s in data['summaries'].items():writer.writerow(dict(scope='within_model',group=rid,run_id=rid,label=data['label'],arm=arm,**s))
        for name,data in groups.items():
            for r in data['rows']:
                for arm,s in r['summaries'].items():writer.writerow(dict(scope='cross_model',group=name,run_id=r['run_id'],label=r['label'],arm=arm,**s))
    lines=['# 相同场景交集比较','',f"固定数据集：{len(cases)}张图。只读取已保存逐图分数；没有模型调用。",'',
           '筛选规则：只按合法JSON状态取交集，不看分数高低。同一模型三组都成功的场景用于组内比较；跨模型表进一步要求所列全部模型三组均成功。',
           '', '交集比较的是共同成功场景上的条件表现；失败可能集中于难图，因此不能替代全样本分数与有效率。交集不会统一预算、提示、推理通道。', '',
           '## 同一模型内：三条件共同成功场景','',
           '| 模型/设置 | 共同场景数 | 描述去图 | 原图 | 图＋描述 | 原图−描述（百分点） |',
           '|---|---:|---:|---:|---:|---:|']
    def fmt(x):return '—' if x is None else f'{x:.2f}'
    for data in by_model.values():
        lines.append('| '+' | '.join([data['label'],str(data['n']),*[fmt(data['summaries'][a]['relation_f1']) for a in ARMS],fmt(data['paired_contrasts']['G3_image minus G2_note']['delta_pp'])])+' |')
    lines.extend(['','每行内部可以配对比较；不同行使用各自交集，不能由该表直接跨模型排名。'])
    for data in groups.values():
        lines.extend(['',f"## 跨模型：{data['label']}",'',f"共同场景 {data['n']}/{len(cases)}；N分布：{json.dumps(data['by_n'],ensure_ascii=False)}。",'',
                      '| 模型/设置 | 描述去图 | 原图 | 图＋描述 |','|---|---:|---:|---:|'])
        for r in data['rows']:lines.append('| '+' | '.join([r['label'],*[fmt(r['summaries'][a]['relation_f1']) for a in ARMS]])+' |')
        lines.extend(['', '场景ID：'+(', '.join(data['case_ids']) or '空交集')])
    lines.extend(['','同一交集内的均值差等于逐场景差值的均值。配对区间、物体分、位置误差、两两模型交集见analysis.json；summary.csv提供下载。'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    assert digest(score_path)==score_sha, 'Scoring inputs changed during analysis'
    print(json.dumps(dict(dataset=len(cases),original_scores_unchanged=True,group_sizes={k:v['n'] for k,v in groups.items()},out=str(out)),ensure_ascii=False))


if __name__=='__main__':
    main()
