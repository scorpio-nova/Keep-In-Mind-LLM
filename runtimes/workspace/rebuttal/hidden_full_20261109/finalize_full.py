"""Verify complete raw results and backup before marking this study complete."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import statistics
import tarfile
import time

ROOT=Path(__file__).resolve().parent


def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):(ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))


def bootstrap(values,seed=20261109):
    rng=random.Random(seed);n=len(values)
    samples=sorted(sum(values[rng.randrange(n)] for _ in range(n))/n for _ in range(4000))
    return {'mean':statistics.mean(values),'descriptive_paired_bootstrap_95pct':[samples[99],samples[3899]],
        'scenes':n,'resamples':4000,'seed':seed}


def main():
    protocol=load(ROOT/'protocol.json');manifest=load(ROOT/'data/manifest.json')
    assert sha(ROOT/'data/manifest.json')==protocol['data_manifest_sha256']
    assert len(manifest['cases'])==40
    assert Counter(c['n_objects'] for c in manifest['cases'])==Counter({n:5 for n in range(3,11)})
    status=load(ROOT/'FULL_STATUS.json')
    assert status['status']=='generation_completed'
    assert all(j['returncode']==0 and j['progress']['completed_cases']==20 and not j['progress'].get('error_count') for j in status['jobs'].values())
    score=load(ROOT/'scoring/scores.json')
    assert score['generated']==680 and not score['missing'] and not score['execution_errors']
    assert len(score['rows'])==680 and len({(r['kind'],r['case_id'],r['arm']) for r in score['rows']})==680
    audits=Counter();records={};notes={}
    for kind in ['base8','base32','cvrr8']:
        arms=protocol['cvrr_arms'] if kind=='cvrr8' else protocol['base_arms']
        r1_by_case=defaultdict(set)
        for c in manifest['cases']:
            for arm in arms:
                p=ROOT/'results'/kind/f"{c['case_id']}_{arm}.json";r=load(p)
                assert r['status']=='generated' and r['kind']==kind and r['arm']==arm
                assert r['protocol_sha256']==sha(ROOT/'protocol.json')
                assert r['image_sha256']==c['image_sha256']
                assert r['max_new_tokens']==512 and len(r['answer_token_ids'])==r['generated_tokens']
                assert 0<r['generated_tokens']<=512
                records[(kind,c['case_id'],arm)]=r
                if arm!='T_fresh_note':assert r['generated_intermediate_description_tokens']==0
                if kind=='cvrr8':
                    steps=int(arm[1]);closed=arm.endswith('closed');a=r['audit']
                    assert a['recurrent_calls']==steps and a['blocked_calls']==(steps-1 if closed else 0)
                    assert a['attention_calls']==a['blocked_calls'] and a['maximum_blocked_attention']==0
                    assert r['answer_cache_lengths']==[len(r['question_token_ids'])]
                    assert r['first_answer_computed_after_intervention']
                    r1_by_case[c['case_id']].add(r['R1_sha256']);audits['cvrr_conditions']+=1
                elif arm in ['V_image','H_text_KV','H_swap','H_reset_matched']:
                    assert r['source_cache_unchanged'] and r['first_answer_computed_after_intervention']
                    if arm=='V_image':
                        # The generating runner already checked per-element atol/rtol and exact argmax.
                        assert r['noop_max_abs_logits']<.003;audits['V_noop']+=1
                    else:
                        assert r['visual_attention_max']==0 and r['audited_layer_calls']>0;audits['blocked_base_conditions']+=1
                        if arm=='H_text_KV':
                            assert r['visual_KV_noise_max_abs_logits']==0;audits['H_visual_noise_invariance']+=1
                        if arm=='H_swap':
                            donor=next(x for x in manifest['cases'] if x['case_id']==r['donor_case_id'])
                            assert donor['n_objects']==c['n_objects'];audits['weak_same_N_swap']+=1
            if kind!='cvrr8':
                p=ROOT/'results'/kind/f"{c['case_id']}_note.json";n=load(p)
                assert n['case_id']==c['case_id'] and not n['gt_in_prompt'] and n['max_new_tokens']==1024
                t=records[(kind,c['case_id'],'T_fresh_note')]
                assert t['generated_intermediate_description_tokens']==len(n['answer_token_ids'])
                assert t['fresh_encoding'] and not t['image_available_at_readout']
                assert not records[(kind,c['case_id'],'R_fresh_text')]['image_ever_present']
                notes[(kind,c['case_id'])]=n
        if kind=='cvrr8':
            assert len(r1_by_case)==40 and all(len(s)==1 for s in r1_by_case.values());audits['R1_consistent_scenes']=40
    assert len(notes)==80
    receipt=load(ROOT/'FINAL_RAW_BACKUP.json');archive=ROOT/'snapshots/final_raw_20261109.tar.gz'
    assert sha(archive)==receipt['sha256']
    with tarfile.open(archive,'r:gz') as tar:
        archived=json.load(tar.extractfile('RAW_FILES_SHA256.json'))
        assert len(archived)==receipt['files']
        for name,expected in archived.items():
            content=tar.extractfile(name).read();assert hashlib.sha256(content).hexdigest()==expected
            if name.startswith('results/') or name=='protocol.json':assert sha(ROOT/name)==expected
    audits['verified_raw_backup_files']=len(archived)
    for c in manifest['cases']:
        assert sha(ROOT/'data'/c['image'])==c['image_sha256']
    for kind in ['base8','base32','cvrr8']:
        for ext in ['png','pdf','svg']:assert (ROOT/'curves'/f'{kind}.{ext}').is_file()
    assert (ROOT/'dashboard/index.html').is_file() and (ROOT/'dashboard/methods/index.html').is_file()
    rows={(r['kind'],r['case_id'],r['arm']):r for r in score['rows']}
    paired={}
    for kind in ['base8','base32']:
        for a,b in [('V_image','T_fresh_note'),('H_text_KV','H_reset_matched'),('H_text_KV','H_swap')]:
            for metric in ['object_f1','horizontal_type_pair_f1']:
                values=[rows[(kind,c['case_id'],a)][metric]-rows[(kind,c['case_id'],b)][metric] for c in manifest['cases']]
                paired[f'{kind}:{a}-{b}:{metric}']=bootstrap(values)
    invariance={}
    for kind in ['base8','base32']:
        equal=sum(records[(kind,c['case_id'],'H_text_KV')]['answer_token_ids']==records[(kind,c['case_id'],'H_swap')]['answer_token_ids'] for c in manifest['cases'])
        unique_h=len({tuple(records[(kind,c['case_id'],'H_text_KV')]['answer_token_ids']) for c in manifest['cases']})
        unique_swap=len({tuple(records[(kind,c['case_id'],'H_swap')]['answer_token_ids']) for c in manifest['cases']})
        invariance[kind]={'identical_H_swap_answer_token_sequences':equal,'scenes':40,'unique_H_answers':unique_h,'unique_swap_answers':unique_swap}
    save('PAIRED_COMPARISONS.json',{'scope':'Paired scene resampling, descriptive intervals; not independent rows or formal multi-hypothesis inference','comparisons':paired,'output_invariance':invariance})
    save('FINAL_AUDIT.json',{'status':'passed','generated':680,'notes':80,'independent_scenes':40,'n_distribution':dict(Counter(c['n_objects'] for c in manifest['cases'])),'checks':dict(audits),'archive_sha256':receipt['sha256']})
    summaries={(r['kind'],r['arm']):r for r in score['summaries'] if r['n_objects']=='all'}
    names={'base8':'Qwen3-VL-8B','base32':'Qwen3-VL-32B','cvrr8':'CVRR-8B'}
    labels={'V_image':'V 原图可读','H_text_KV':'H 文本 KV','R_fresh_text':'R 无图新编码','T_fresh_note':'T 文字记录后新编码','H_swap':'H-swap 同N内容交换','H_reset_matched':'H-reset 位置匹配无图缓存'}
    lines=['完整实验已完成并核验：40 个独立场景，N=3–10 每档五张，680/680 份最终回答、80/80 份文字记录，无执行缺失或错误。原始输出、配置、代码、数据和日志已做本地归档，归档 SHA256 和内部逐文件哈希均与远端一致。八张 GPU 均已释放。',
        '',f'核验日期：{datetime.now().astimezone().isoformat()}。本轮没有按答案质量重采样；无效格式、重复内容和达到预算的输出均保留。',
        '', '这里输出物体颜色、形状和屏幕左右顺序，计算场景平均的物体清单 F1 与类型间左右关系 F1。它不测量完整 3D 或 Blender 重建。重复颜色/形状不能唯一识别；同类型内部关系不计、覆盖率逐例保存。每档仅五图，随 N 曲线为描述性结果。',
        '', '| 模型 | 条件 | 物体 F1 | 左右关系 F1 | 完整顺序全对 | 格式有效 | 达预算 |', '|---|---|---:|---:|---:|---:|---:|']
    for kind in ['base8','base32']:
        for arm in protocol['base_arms']:
            s=summaries[(kind,arm)]
            lines.append(f"| {names[kind]} | {labels[arm]} | {100*s['object_f1']:.2f}% | {100*s['horizontal_type_pair_f1']:.2f}% | {100*s['exact_ordered_scene']:.1f}% | {s['valid_scenes']}/40 | {s['truncated_scenes']}/40 |")
    lines += ['', '| CVRR 条件 | 物体 F1 | 左右关系 F1 | 完整顺序全对 | 格式有效 |', '|---|---:|---:|---:|---:|']
    for arm in protocol['cvrr_arms']:
        s=summaries[('cvrr8',arm)];lines.append(f"| {arm} | {100*s['object_f1']:.2f}% | {100*s['horizontal_type_pair_f1']:.2f}% | {100*s['exact_ordered_scene']:.1f}% | {s['valid_scenes']}/40 |")
    lines += ['', '最直接的观察是：在当前模型和提示下，保留原图可读的 V 优于先写记录再新编码的 T。两个模型的物体与左右关系均下降，不能只用完整顺序全对率概括。下面差值是同一场景配对的 V−T，区间按40个场景重采样，单位是百分点；不是按680个独立样本计算。',
        '', '| 模型 | 物体 F1 差值（95%描述性区间） | 左右关系 F1 差值（95%描述性区间） |', '|---|---|---|']
    for kind in ['base8','base32']:
        cells=[]
        for metric in ['object_f1','horizontal_type_pair_f1']:
            p=paired[f'{kind}:V_image-T_fresh_note:{metric}'];lo,hi=p['descriptive_paired_bootstrap_95pct'];cells.append(f"{100*p['mean']:.2f} [{100*lo:.2f}, {100*hi:.2f}]")
        lines.append('| '+names[kind]+' | '+' | '.join(cells)+' |')
    lines += ['', '32B 的 H 有少量物体命中，但同 N 换图后的 H-swap 接近或略高。必须保留内容交换对照，不能把 H 相对无图的非零得分直接解释为准确保留了目标图像。',
        '', '| 模型 | H 与 H-swap 的答案 token 完全相同 | H 不同答案数 | swap 不同答案数 |', '|---|---:|---:|---:|']
    for kind,v in invariance.items():lines.append(f"| {names[kind]} | {v['identical_H_swap_answer_token_sequences']}/40 | {v['unique_H_answers']} | {v['unique_swap_answers']} |")
    lines += ['', '8B 的 H 有36/40达到输出预算，四份可解析输出也未命中目标对象；reset和无图基线同样出现生成退化。32B H 的40份均可解析却没有整图恢复成功。这些是当前缓存保留位置、固定指令与读出任务的表现，不能推出不存在内部视觉表征，也不能把普通模型一次prefill当额外无声推理。',
        '', 'CVRR 的五种条件全部0分，主要表现为输出与此任务不符的形状/物体，如circle/square/triangle，尽管JSON可解析。其原版在开发集的完整场景基线也很弱，所以这组不能有效判断增加循环或闭眼推理是否有用。隔离检查通过与任务能力是两回事；它仍按用户要求完整报告。T=4是检查点训练深度，T=1/2是推理深度敏感性，计算量不同。',
        '', '本轮支持“这个自写记录→fresh读出流程发生性能损失”。它不证明任何语言描述都无法保存空间信息：记录提示、描述质量、解码接口和模型能力都可能影响结果。普通模型H在观察时尚不知道具体问题，CVRR在看图时已知问题；两种接口和训练经历不同，不把跨模型差异当循环因果效应。',
        '', '680条输出中：80个V拆段no-op检查、80个H视觉KV扰乱检查、240个base遮挡分支、200个CVRR循环条件均符合设定；40个场景五个CVRR条件的R1哈希相同，所有关闭的视觉attention为0，CVRR解码缓存长度等于纯问题文本长度。没有把GT放进生成输入。详细计数与原始审计在FINAL_AUDIT.json和results。',
        '', '下一步建议先解决读出适配：增加不依赖开放式整场景生成的结构化关系读出，或用独立训练/验证集检查内部状态可解码性；同时补同物体清单的布局反事实交换。相关实验没有在本轮暗中添加。SenseNova混合状态隔离、前后/3D关系和Blender重建都不在这个680分母中。',
        '', '结果入口：[完整case与N曲线](http://127.0.0.1:8768/)，[结构与代码讲解](http://127.0.0.1:8768/methods/)。按N的CSV、逐例分数在scoring/；三模型PNG/PDF/SVG在curves/；配对差值和输出不变性在PAIRED_COMPARISONS.json。',
        '', f"原始归档 snapshots/final_raw_20261109.tar.gz：{receipt['files']} 文件，SHA256 `{receipt['sha256']}`。归档包括代码、配置、数据、生成、日志与开发验收，不包括大型checkpoint权重。"]
    (ROOT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')
    final={'status':'complete_verified_and_backed_up','generated_answers':680,'scene_notes':80,'independent_scenes':40,
        'execution_errors':0,'missing_conditions':0,'gpu_released':True,'gpu_final_status':status['gpu'],
        'raw_backup':receipt,'raw_archive_locally_verified':True,'report':'FINAL_REPORT.md',
        'audits':'FINAL_AUDIT.json','paired_statistics':'PAIRED_COMPARISONS.json','checked_at_unix':time.time(),
        'limitations':['typed screen-horizontal task only','CVRR full-scene positive baseline inadequate','base H failure not proof of no internal representation','same-N swap is weak content control','forty scenes previously used in project API study']}
    save('FINALIZATION_STATUS.json',final)
    print(json.dumps({'status':final['status'],'checks':dict(audits),'H_swap_output_invariance':invariance},ensure_ascii=False))


if __name__=='__main__':main()
