"""Read-only full experiment audit and compact reproducible report; no model/API calls."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import csv
import hashlib
import json
import statistics
import time
from worker import read, atomic, sha, verify, history
from metrics import parse
from experiments.anti_shortcut_20261107.protocol import agreement, normalize, score

ROOT=Path(__file__).resolve().parent


def main():
    m=read(ROOT/'manifest.json');verify(m)
    assert m['sampling_regimes']==['greedy']
    files=list((ROOT/'greedy/results/qwen122').glob('*.json'))
    assert len(files)==100
    assert not list((ROOT/'model_default').rglob('*.json'))
    units={u['id']:u for u in m['units']};rows=[];points=[];pair_rows=[];call_count=0;s0_count=0
    evidence={};checked_calls={};seen=set();constant_pass=0
    for unit in m['units']:
        s0path=ROOT/'shared_s0/qwen122'/(unit['id']+'.json');s0=read(s0path)
        assert s0['configuration_sha256']==m['configuration_sha256'] and sha(s0['turn'])==s0['s0_sha256']
        assert s0['turn']['enable_thinking'] is False and s0['turn']['stage']=='s0_shared'
        s0_count+=1;valid=[]
        for branch in unit['branches']:
            path=ROOT/'greedy/results/qwen122'/(unit['id']+'_'+branch['name']+'.json')
            record=read(path);assert record['configuration_sha256']==m['configuration_sha256']
            assert record['turns'][1]==s0['turn'] and record['s0_sha256']==s0['s0_sha256']
            assert record['queries']==branch['queries'] and record['regime']=='greedy' and record['enable_thinking'] is False
            assert record['unit_id']==unit['id'] and record['branch']==branch['name']
            assert (unit['id'],branch['name']) not in seen;seen.add((unit['id'],branch['name']))
            turns=record['turns'];assert turns[0]['content']==unit['initial_prompt']
            if record['status']=='complete':assert len(turns)==2+2*len(branch['prompts'])
            for i,turn in enumerate(turns):
                if turn['role']!='assistant':continue
                stage='s0_shared' if i==1 else branch['name']+'-'+str((i-3)//2)
                cp=ROOT/'calls/qwen122'/unit['id']/('greedy_'+stage+'.json');call=read(cp)
                assert turn==call
                if str(cp) in checked_calls:continue
                messages=[dict(role='system',content=unit['system'])]+history(turns[:i])
                assert call['request_messages_sha256']==sha(messages)
                assert call['enable_thinking'] is False and call['reasoning_content'] is None
                assert call['prompt'].endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
                assert call['prompt_sha256']==hashlib.sha256(call['prompt'].encode()).hexdigest()
                assert call['input_tokens']==len(call['prompt_token_ids'])
                assert call['max_new_tokens']==262144-call['input_tokens']
                assert call['output_tokens']==len(call['generated_token_ids'])
                assert call['sampling_policy']==m['models']['qwen122']['policies']['greedy']
                assert call['model_revision']==m['models']['qwen122']['revision']
                request=read(ROOT/'requests/qwen122'/unit['id']/('greedy_'+stage+'.json'))
                assert request['state']=='returned' and request['call_sha256']==sha(call)
                assert call['generation_parameters']['do_sample'] is False
                if call['finish_reason']=='stop':assert call['generated_token_ids'][-1] in m['models']['qwen122']['generation_config']['eos_token_id']
                checked_calls[str(cp)]=call;call_count+=1
            contents=[t['content'] for t in turns[3::2]]
            if record['status']=='complete':
                assert sha(record['metrics'])==sha(parse(contents,branch,unit))
                assert sha(record['strict_metrics'])==sha(parse(contents,branch,unit,True))
            graph_valid=record['status']=='complete' and record['metrics']['valid']
            if graph_valid:
                metrics=record['metrics'];canonical=normalize(metrics['edges'],unit['objects'],unit['dimension'])
                valid.append((record,canonical))
                if len({edge[2] for edge in metrics['edges']})==1 and metrics['consistent']:constant_pass+=1
            rows.append(dict(model='qwen122_nonthinking',unit=unit['id'],dim=unit['dimension'],n=unit['n_objects'],
                branch=branch['name'],status=record['status'],graph_valid=graph_valid,
                strict_format_valid=bool(record['strict_metrics']['valid']),C=record['metrics']['consistent'] if graph_valid else None,
                success=record['metrics']['success'] if graph_valid else None,privacy='unknown_not_judged',
                s0_sha256=s0['s0_sha256'],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                canonical=[[list(k),v] for k,v in canonical.items()] if graph_valid else None))
        pairs=[]
        for (left,_),(right,_) in combinations(valid,2):
            assert left['s0_sha256']==right['s0_sha256']
            value=agreement(left['metrics']['edges'],right['metrics']['edges'],unit['objects'],unit['dimension'])
            pairs.append(value);pair_rows.append(dict(unit=unit['id'],dim=unit['dimension'],N=unit['n_objects'],left=left['branch'],right=right['branch'],A=value))
        cs=[int(row[0]['metrics']['consistent']) for row in valid]
        controls=[]
        labels=['LEFT','RIGHT'] if unit['dimension']==1 else ['NW','NE','SW','SE']
        for label in labels:
            edges=[[(q['object_a'],q['object_b'],label) for q in b['queries']] for b in unit['branches']]
            controls.extend(agreement(a,b,unit['objects'],unit['dimension']) for a,b in combinations(edges,2))
        for metric,values in [('C_raw',cs),('A',pairs)]:
            points.append(dict(model='qwen122_nonthinking',regime='greedy',screen='all',dim=unit['dimension'],N=unit['n_objects'],metric=metric,
                value=statistics.mean(values) if values else None,sample_sd=statistics.stdev(values) if len(values)>1 else None,
                n_retained=len(valid),n_planned=5,pairs_retained=len(pairs),pairs_planned=10,
                constant_label_A=statistics.mean(controls),s0_count=1))
    assert s0_count==20 and len(seen)==100 and constant_pass==0
    assert len(checked_calls)==len(list((ROOT/'calls/qwen122').rglob('*.json')))==400
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and (path.parts[len(ROOT.parts)] in ['calls','requests','shared_s0','greedy','frozen','workers','preflight'] or path.name in m['source_sha256'] or path.name=='manifest.json'):
            evidence[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    atomic(ROOT/'EVIDENCE_SHA256.json',evidence)
    report=dict(status='audit_passed',at=time.time(),configuration_sha256=m['configuration_sha256'],terminal=100,
        statuses=dict(Counter(x['status'] for x in rows)),graph_valid=sum(x['graph_valid'] for x in rows),strict_format_valid=sum(x['strict_format_valid'] for x in rows),
        fresh_s0=s0_count,calls=call_count,all_requests_greedy=True,all_requests_enable_thinking_false=True,all_full_context_budgets=True,
        full_response_history_hashes_verified=True,all_S0_hashes_and5branch_sharing_verified=True,
        finish_reasons=dict(Counter(x['finish_reason'] for x in checked_calls.values())),
        generated_think_marker_calls=sum(bool(x.get('generated_think_marker_present')) for x in checked_calls.values()),
        constant_label_C_passes=constant_pass,privacy_judged=0,privacy_unknown=100,model_default_calls=0,
        source_files_hashed=len(evidence),query_design_sha256=m['question_design']['full_units_sha256'],
        mean_C_by_dimension={str(d):statistics.mean(x['C'] for x in rows if x['dim']==d and x['graph_valid']) for d in [1,2]},
        mean_A_by_dimension={str(d):statistics.mean(p['value'] for p in points if p['dim']==d and p['metric']=='A' and p['value'] is not None) for d in [1,2]},
        A_aggregation='Mean branch pairs within each unit, then equal mean of units. Pair SD descriptive, not CI.',
        source_visibility='Response-only with native enable_thinking=False; no claim about inaccessible internal computation')
    atomic(ROOT/'AUDIT.json',report);atomic(ROOT/'ROWS.json',rows);atomic(ROOT/'RESULTS.json',dict(rows=rows,points=points,audit=report))
    for name,data in [('POINTS_MEAN_SD.csv',points),('PAIR_SCORES.csv',pair_rows)]:
        with (ROOT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    text=f'''# Qwen3.5-122B-A10B 非 thinking · Greedy V3\n\n100/100 条完整生成，{report['graph_valid']}/100 可评分；20/20 个新 S₀，各自共享5分支。400/400 调用核验 enable_thinking=False、greedy、完整历史与context-input预算；原始输出无生成的think标记。\n\n使用已修补N3/N5方向的完整100套V3题组，12套变化、88套原样；未覆盖旧实验，未运行model-default。模型 revision/BF16/SDPA同基线。隐私判分未运行，100条均标unknown，不作为clean；严格JSON格式通过与隐私严格筛选分开。\n\n| 维度 | C均值（可评分轨迹） | A均值（先unit内分支对，再unit均值） |\n|---|---:|---:|\n| 1D | {report['mean_C_by_dimension']['1']:.4f} | {report['mean_A_by_dimension']['1']:.4f} |\n| 2D | {report['mean_C_by_dimension']['2']:.4f} | {report['mean_A_by_dimension']['2']:.4f} |\n\n曲线逐N标有效轨迹/计划5、有效分支对/计划10。阴影是±1样本SD，不是CI/SE；A的分支对共享端点。每维每N只有1个实际S₀，不能据此给跨S₀置信区间。灰线为无条件均匀独立标签参考，橙色为完整5分支恒定标签A负控。缺分数为空，不填0。\n\nAUDIT.json保存全量复核；EVIDENCE_SHA256.json保存原始call/request/result/S₀源哈希；所有原始资料在远端单独归档。本条件未排除所有trivial策略，response-only不提供不可见内部状态保证。\n'''
    (ROOT/'REPORT.md').write_text(text)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
