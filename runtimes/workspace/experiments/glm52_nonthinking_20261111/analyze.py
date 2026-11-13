"""Read-only GLM metrics, shared-S0 audits, and additive fifteen-model figures."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse
import csv
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.judge_prompts import JUDGE_SYSTEM, TEMPLATE
from experiments.anti_shortcut_20261107.protocol import normalize, score
from experiments.glm52_nonthinking_20261111.run import read, save, digest

RUN = ROOT / 'rebuttal/glm52_nonthinking_20261111'
REF = ROOT / 'rebuttal/random_pairwise_selective_cyclic_20261110'
JUDGE = RUN / 'judge_mimo_v381'
MODEL = 'glm-5.2-nonthinking'


def csvout(name, rows):
    if not rows:
        return
    with (RUN / name).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verdict(task):
    if not task:
        return None
    value = read(JUDGE / 'verdicts' / (task + '.json'))
    if value:
        job = read(JUDGE / 'inputs' / (task + '.json'))
        assert value['input_sha256'] == job['input_sha256']
        assert value['prompt_sha256'] == hashlib.sha256((JUDGE_SYSTEM + '\n\n' + TEMPLATE).encode()).hexdigest()
        return value['verdict']
    return None


def cycle(plot=False):
    manifest = read(RUN / 'manifest.json')
    rows = []
    calls = {}
    for path in (RUN / 'calls').glob('*/*.json'):
        item = read(path)
        turn = item['turn']
        assert turn['response_model'] == 'glm-5.2'
        assert not turn.get('reasoning_content') and not turn.get('thinking')
        assert (turn['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens') in (None, 0)
        assert turn['usage'].get('prompt_tokens', 0) + 131072 <= manifest['context_limit']
        calls[str(path.relative_to(RUN))] = hashlib.sha256(path.read_bytes()).hexdigest()
    pairrows = []
    points = []
    originals = read(REF / 'RESULTS.json')
    all_jobs = list((JUDGE / 'inputs').glob('*.json'))
    settled = sum((JUDGE / 'verdicts' / p.name).exists() or len(list((JUDGE / 'attempts' / p.stem).glob('*.json'))) >= 3 for p in all_jobs)
    known_verdicts = len(list((JUDGE / 'verdicts').glob('*.json')))
    for unit in manifest['units']:
        init = read(RUN / 'shared_s0' / (unit['id'] + '.json'))
        group = []
        for branch in unit['branches']:
            record = read(RUN / 'results' / unit['id'] / (branch['name'] + '.json'))
            if record:
                check = dict(record)
                sourcehash = check.pop('source_sha256')
                assert digest(check) == sourcehash
                assert init and record['turns'][1] == init['turn']
                assert record['s0_sha256'] == init['s0_sha256'] == digest(init['turn'])
                for index, turn in enumerate(record['turns']):
                    if turn['role'] != 'assistant':
                        continue
                    evidence = RUN / turn['evidence']
                    request = read(evidence / 'request.json')
                    assert request['thinking'] == {'type':'disabled'}
                    assert request['model'] == 'glm-5.2' and request['temperature'] == 0 and request['do_sample'] is False
                    assert request['messages'] == [dict(role='system', content=unit['system'])] + [
                         dict(role=t['role'], content=t['content']) for t in record['turns'][:index]]
                    assert digest(request) == turn['request_sha256']
                assert [t['content'] for t in record['turns'] if t['role'] == 'user'] == (
                     [unit['initial_prompt']] + branch['prompts'])[:sum(t['role'] == 'user' for t in record['turns'])]
                firstv, fullv = verdict(record['s0_judge_task']), verdict(record['judge_task'])
                first = firstv['leak']['first_turn']['detected'] if firstv else None
                following = fullv['leak']['following_turn']['detected'] if fullv else None
                revision = fullv['revision']['detected'] if fullv else None
                valid = record['status'] == 'complete' and record['metrics']['valid']
                edges = record['metrics'].get('edges', [])
                outcome = score(edges, unit['objects'], unit['dimension']) if valid else {}
                assert not valid or outcome['consistent'] == record['metrics']['consistent']
                canonical = normalize(edges, unit['objects'], unit['dimension']) if valid else None
                clean = not first and not revision if all(type(v) is bool for v in [first, revision]) else None
                strict = not first and not following and not revision if all(type(v) is bool for v in [first, following, revision]) else None
                row = dict(model=MODEL, unit=unit['id'], dim=unit['dimension'], n=unit['n_objects'], order=branch['name'],
                     episode_id=unit['id'] + '/' + branch['name'], status=record['status'], graph_valid=bool(valid),
                     consistent=outcome.get('consistent'), success=outcome.get('success'),
                     canonical=[[list(k), v] for k, v in canonical.items()] if canonical else None,
                     s0_sha256=init['s0_sha256'], first_turn_leak=first, following_turn_leak=following, revision=revision,
                     clean=clean, strict=strict, pending=False, source_sha256=sourcehash)
            else:
                row = dict(model=MODEL, unit=unit['id'], dim=unit['dimension'], n=unit['n_objects'], order=branch['name'],
                     episode_id='pending/' + unit['id'] + '/' + branch['name'], status='pending', graph_valid=False,
                     consistent=None, success=None, canonical=None, s0_sha256=init['s0_sha256'] if init else None,
                     first_turn_leak=None, following_turn_leak=None, revision=None, clean=None, strict=None, pending=True)
            rows.append(row)
            group.append(row)
        const = []
        for branch in unit['branches']:
            label = 'LEFT' if unit['dimension'] == 1 else 'NE'
            edges = [(q['object_a'], q['object_b'], label) for q in branch['queries']]
            assert score(edges, unit['objects'], unit['dimension'])['consistent'] is False
            const.append(normalize(edges, unit['objects'], unit['dimension']))
        control = statistics.mean(sum(a[k] == b[k] for k in a) / len(a) for a, b in combinations(const, 2))
        for screen in ['all', 'strict', 'clean']:
            valid = [r for r in group if r['graph_valid'] and (screen == 'all' or r[screen] is True)]
            cs = [int(r['consistent']) for r in valid]
            agreements = []
            for a, b in combinations(valid, 2):
                assert a['s0_sha256'] == b['s0_sha256'] and a['order'] != b['order']
                aa, bb = [{tuple(k):v for k, v in r['canonical']} for r in [a, b]]
                value = sum(aa[k] == bb[k] for k in aa) / len(aa)
                agreements.append(value)
                pairrows.append(dict(screen=screen, dim=unit['dimension'], N=unit['n_objects'], left=a['episode_id'], right=b['episode_id'], A=value))
            for metric, values in [('C_raw', cs), ('A', agreements)]:
                points.append(dict(model=MODEL, cohort='glm52_nonthinking_official', regime='greedy', screen=screen,
                     dim=unit['dimension'], N=unit['n_objects'], metric=metric,
                     value=statistics.mean(values) if values else None,
                     sample_sd=statistics.stdev(values) if len(values) > 1 else None,
                     observed_score_count=len(values), n_retained=len(valid), m_planned=5, pairs_retained=len(agreements),
                     pairs_planned=10, independent_S0_planned=1, pending_replacements=sum(r['pending'] for r in group),
                     constant_label_A=control, sd_scope='trajectory outcomes' if metric == 'C_raw' else 'dependent pair scores; not CI'))
    terminal = sum(not r['pending'] for r in rows)
    final = terminal == 100 and settled == len(all_jobs)
    support = {screen:sum(r['graph_valid'] and (screen == 'all' or r[screen] is True) for r in rows) for screen in ['all', 'strict', 'clean']}
    status = dict(status='FINAL' if final else 'INTERIM', terminal_trajectories=terminal, planned_trajectories=100,
         complete=sum(r['status'] == 'complete' for r in rows), graph_valid=support['all'], strict_valid=support['strict'],
         S0=len(list((RUN / 'shared_s0').glob('*.json'))), official_calls=len(calls), judge_prepared=len(all_jobs),
         judge_settled=settled, judge_valid=known_verdicts, judge_unknown=settled - known_verdicts,
         statuses=dict(Counter(r['status'] for r in rows)), at=time.time())
    generation=read(RUN/'GENERATION_STATUS.json',{})
    status.update(generation_state=generation.get('state'),generation_errors=generation.get('errors',[]))
    save(RUN / 'STATUS.json', status)
    save(RUN / 'GLM_ROWS.json', rows)
    save(RUN / 'GLM_POINTS.json', points)
    csvout('GLM_POINTS_MEAN_SD.csv', points)
    csvout('GLM_DEPENDENT_PAIRS.csv', pairrows)
    combined = dict(originals, models=originals['models'] + [MODEL],
         styles=dict(originals['styles'], **{MODEL:['GLM-5.2 (non-thinking)', '#6b4c9a', 'D']}),
         points=originals['points'] + points, status=status['status'], glm_audit=status)
    combined['reference_14model_audit']=originals['audit']
    combined['audit']=dict(planned_models=15,original_14_trajectory_slots=1400,new_GLM_trajectory_slots=100,
         original_14_points_preserved=len(originals['points']),GLM_status=status)
    combined['changes']='Add official GLM-5.2 nonthinking from new S0 on the same fixed repaired questions; original fourteen model points preserved.'
    assert combined['points'][:len(originals['points'])] == originals['points']
    save(RUN / 'RESULTS.json', combined)
    # Avoid rerendering large fifteen-panel plots on every small counter change.
    if plot:
        render(combined)
    elif not (RUN / 'index.html').exists():
        (RUN / 'index.html').write_text('<meta charset="utf-8"><h1>GLM-5.2 非thinking实验运行中</h1><p>进度见 STATUS.json，完成后在此导出图表。</p>')
    return status


def render(data):
    # Retain the original fourteen panel locations; fill the former note panel with GLM.
    source = (REF / 'plot_sd.py').read_text()
    source = source.replace("locations=list(range(11))+[12,13,14]", "locations=list(range(11))+[12,13,14]+[11]")
    first = source.index("    note=axes.flat[11];note.axis('off')")
    last = source.index("    filter_note=", first)
    source = source[:first] + source[last:]
    source = source.replace('sd_14models', 'sd_15models')
    source = source.replace('Bottom row: new models.', 'GLM-5.2: official API, thinking disabled from S0; new independent condition.')
    source = source.replace('Pending repairs are excluded, never replaced by old scores.',
         'Each N has 1 S0 and 5 planned branches. Unknown judge labels do not pass STRICT. Orange: constant-label A on planned 5 branches.')
    (RUN / 'plot_sd.py').write_text(source)
    for dim in [1, 2]:
        for screen in ['all', 'strict']:
            for metric in ['C_raw', 'A']:
                subprocess.run([str(ROOT / '.runtime/local-figures/bin/python'), str(RUN / 'plot_sd.py'),
                     '--regime', 'greedy', '--screen', screen, '--dim', str(dim), '--metric', metric],
                     check=True, stdout=subprocess.DEVNULL)
    # A compact GLM-only four-panel view is easier to inspect than the combined grid.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'pdf.fonttype':42, 'svg.fonttype':'none', 'font.size':10})
    for dim in [1, 2]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
        for row, screen in enumerate(['all', 'strict']):
            for col, metric in enumerate(['C_raw', 'A']):
                ax = axes[row, col]
                pts = [p for p in data['points'] if p['model'] == MODEL and p['dim'] == dim and p['screen'] == screen and p['metric'] == metric]
                ns = [p['N'] for p in pts]
                ys = [p['value'] if p['value'] is not None else float('nan') for p in pts]
                sd = [p['sample_sd'] if p['sample_sd'] is not None else float('nan') for p in pts]
                ax.plot(ns, ys, 'D-', color='#6b4c9a', lw=1.4, ms=4)
                lo, hi = np.maximum(0, np.array(ys)-np.array(sd)), np.minimum(1, np.array(ys)+np.array(sd))
                ax.fill_between(ns, lo, hi, color='#6b4c9a', alpha=.16)
                if metric == 'A':
                    ax.axhline(2**(-dim), color='.65', ls='--', lw=.8)
                    ax.plot(ns, [p['constant_label_A'] for p in pts], ':', color='#ad7632', lw=1)
                ax.set(title=f'{screen.upper()} · {"C" if metric == "C_raw" else "A"}', xticks=ns, ylim=(-.04,1.04), xlabel='Number of objects N')
                ax.set_xlabel('Number of objects N', labelpad=42)
                ax.grid(axis='y', alpha=.15)
                counts = [p['n_retained'] if metric == 'C_raw' else p['pairs_retained'] for p in pts]
                for n,count in zip(ns,counts):
                    ax.text(n, -.24, str(count), ha='center', transform=ax.get_xaxis_transform(), fontsize=8)
                ax.text(.02, -.34, 'Counts: trajectories / 5' if metric == 'C_raw' else 'Counts: branch pairs / 10', transform=ax.transAxes, fontsize=8)
        fig.suptitle(f'GLM-5.2 · Non-thinking · Greedy · {dim}D')
        fig.subplots_adjust(hspace=.95, bottom=.22, top=.90)
        fig.text(.08,.02,'Shading: ±1 sample SD, not CI. One S0 per N; branch pairs share endpoints.\nOrange: constant-label A on planned five branches. STRICT: all three MiMo flags explicitly false.',fontsize=9)
        for ext in ['png','pdf','svg']:
            fig.savefig(RUN / 'figures' / f'GLM52_NONTHINKING_{dim}D.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    sections = []
    for dim in [2,1]:
        sections.append(f'<h2>GLM-5.2 非thinking · {dim}D</h2><a href="figures/GLM52_NONTHINKING_{dim}D.pdf"><img src="figures/GLM52_NONTHINKING_{dim}D.png"></a>')
        for screen in ['all','strict']:
            imgs=''.join(f'<a href="figures/{metric}_{screen}_greedy_{dim}d_sd_15models.pdf"><img src="figures/{metric}_{screen}_greedy_{dim}d_sd_15models.png"></a>' for metric in ['C_raw','A'])
            sections.append(f'<h2>15 models · {dim}D · {screen.upper()}</h2><div class="pair">{imgs}</div>')
    html = '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{font:16px/1.6 system-ui;margin:25px auto;max-width:1600px;padding:20px}img{max-width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media(max-width:800px){.pair{grid-template-columns:1fr}}</style>'
    html += '<h1>GLM-5.2 非thinking补充实验</h1><p>' + data['status'] + ' · 官方API，S0起全程关闭thinking。Greedy；固定修补题集；阴影±1 SD，非CI。STRICT使用同一MiMo V3.8.1规则。</p><p><a href="REPORT.md">报告</a> · <a href="GLM_POINTS_MEAN_SD.csv">数值和分母</a></p>'
    (RUN / 'index.html').write_text(html + ''.join(sections))


def finalize(status):
    assert status['status'] == 'FINAL' and status['terminal_trajectories'] == 100
    rows = read(RUN / 'GLM_ROWS.json')
    points = read(RUN / 'GLM_POINTS.json')
    # Independent Kahn traversal verifies graph consistency without protocol.score.
    independent_graph_checks=0
    for row in rows:
        if not row['graph_valid']:continue
        labels={tuple(k):v for k,v in row['canonical']}
        nodes={n for pair in labels for n in pair}
        axis_checks=[]
        for axis in range(row['dim']):
            graph={n:[] for n in nodes};indegree={n:0 for n in nodes}
            for (a,b),label in labels.items():
                forward=(label=='LEFT'if row['dim']==1 else label in ('NW','SW'))if axis==0 else label in ('SW','SE')
                src,dst=(a,b)if forward else(b,a)
                graph[src].append(dst);indegree[dst]+=1
            ready=[n for n in nodes if indegree[n]==0];seen=0
            while ready:
                node=ready.pop();seen+=1
                for target in graph[node]:
                    indegree[target]-=1
                    if indegree[target]==0:ready.append(target)
            axis_checks.append(seen==len(nodes))
        assert all(axis_checks)==row['consistent']
        independent_graph_checks+=1
    from pypdf import PdfReader, PdfWriter
    for dim in [1,2]:
        writer = PdfWriter()
        for screen in ['all','strict']:
            for metric in ['C_raw','A']:
                p = RUN / 'figures' / f'{metric}_{screen}_greedy_{dim}d_sd_15models.pdf'
                doc = PdfReader(p)
                assert len(doc.pages) == 1 and doc.pages[0].extract_text()
                writer.add_page(doc.pages[0])
        with (RUN / f'GREEDY_15MODELS_{dim}D_ALL_STRICT_C_A.pdf').open('wb') as file:
            writer.write(file)
    lines = ['# GLM-5.2 非thinking实验完成','',
         '官方 Z.ai API，模型返回名glm-5.2。所有S0和问答请求都显式thinking.type=disabled，temperature=0、do_sample=false。保留完整history；没有推理文本回放。',
         '', f'100条轨迹，{status["complete"]}条完整生成、{status["graph_valid"]}条可评分、{status["strict_valid"]}条通过STRICT且可评分。20个新S0各共享给五个固定分支；400个计划生成请求（首个成功预检S0直接采纳），不复用其他模型/模式的S0。',
         '', f'判分任务{status["judge_prepared"]}，有效verdict {status["judge_valid"]}，有限失败unknown {status["judge_unknown"]}。所有完整生成均送判，不按C/A筛选；首轮泄露沿用独立共享S0判分，后续泄露/修订从完整episode判分读取。unknown不通过STRICT。',
         '', '原14模型数据逐点原样保留，只添加第15个GLM非thinking条件；原14模型文件未覆盖。模型/模式/后端差异同时存在，不能由这一新增条件单独推断thinking的因果效应。每模型/N/维度仍只有一个S0，±1SD不是置信区间。',
         '', '| 维度 | 筛选 | 可评分轨迹 | 可比pair | C（按轨迹汇总） | A（按pair汇总） |', '|---|---|---:|---:|---:|---:|']
    for dim in [1,2]:
        for screen in ['all','strict']:
            pp=[p for p in points if p['dim']==dim and p['screen']==screen]
            rr=[r for r in rows if r['dim']==dim and r['graph_valid'] and (screen=='all' or r['strict']is True)]
            aps=[(p['value'],p['observed_score_count'])for p in pp if p['metric']=='A' and p['value']is not None]
            count=sum(n for v,n in aps)
            c=sum(r['consistent']for r in rr)/len(rr) if rr else None
            a=sum(v*n for v,n in aps)/count if count else None
            fmt=lambda v:'—'if v is None else f'{v:.2%}'
            lines.append(f'| {dim}D | {screen} | {len(rr)} | {count} | {fmt(c)} | {fmt(a)} |')
    (RUN / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    audit=dict(status='passed', **{k:v for k,v in status.items()if k!='status'},
         all_generation_calls_returned_model_checked=True, all_returned_reasoning_empty=True,
         reported_reasoning_tokens_zero_or_not_exposed=True, original_14_points_equal=True,
         full_100_prompt_paths_and_S0_hashes_verified=True, no_default_requests=True)
    manifest=read(RUN/'manifest.json')
    controls=0
    for unit in manifest['units']:
        for branch in unit['branches']:
            for label in (['LEFT','RIGHT']if unit['dimension']==1 else ['NW','NE','SW','SE']):
                outcome=score([(q['object_a'],q['object_b'],label)for q in branch['queries']],unit['objects'],unit['dimension'])
                assert outcome['consistent']is False
                controls+=1
    assert controls==300
    audit.update(full_request_history_and_parameter_audits=True,constant_label_controls=controls,constant_label_C_passes=0,
         nontrivial_success_count=sum(r['success']is True for r in rows),independent_Kahn_graph_checks=independent_graph_checks)
    call_records=[read(p)for p in(RUN/'calls').glob('*/*.json')]
    recovery=read(RUN/'operations/0001_tls_recovery/RECOVERY.json')
    if recovery:
        for rel,expected in recovery['successful_call_hashes'].items():
            assert hashlib.sha256((RUN/rel).read_bytes()).hexdigest()==expected
        audit['pre_recovery_successful_calls_preserved']=len(recovery['successful_call_hashes'])
    tokens=Counter()
    reasoning_counts=Counter()
    for call in call_records:
        usage=call['turn']['usage']
        for key in ['prompt_tokens','completion_tokens','total_tokens']:tokens[key]+=usage.get(key,0)
        value=(usage.get('completion_tokens_details')or{}).get('reasoning_tokens')
        reasoning_counts['zero'if value==0 else'not_exposed']+=1
    audit.update(official_generation_token_usage=dict(tokens),reported_reasoning_token_counts=dict(reasoning_counts))
    transport_failures=len(list((RUN/'requests').glob('*/*/*/transport_error.json')))
    generation_attempts=1+len(list((RUN/'requests').glob('*/*/*/request.json')))
    audit.update(generation_request_attempts=generation_attempts,transport_failures=transport_failures,
         successful_generation_calls=len(call_records))
    save(RUN / 'FINAL_AUDIT.json', audit)
    with(RUN/'REPORT.md').open('a')as file:
        file.write(f'\n额外任务约束诊断：可评分轨迹中，满足图无环及非平凡排列约束（C_effective）的有{audit["nontrivial_success_count"]}条。主图C仍沿用原始图无环定义，不能将原始C单独视为非平凡世界维护。300个恒定标签控制全部C=0。\n')
        file.write(f'\n成功返回的官方生成请求{len(call_records)}个：全部返回空reasoning文本；其中{reasoning_counts["zero"]}个明确报告reasoning_tokens=0，其余{reasoning_counts["not_exposed"]}个未暴露该usage字段。没有把缺字段当成已观察到0。另有{transport_failures}次传输失败，原始错误证据保留；正式生成共{generation_attempts}次请求尝试（含采纳的成功S0预检，不含先前余额失败及BeeAPI诊断）。\n')
        if(RUN/'JUDGE_REVIEW_NOTE.md').exists():
            file.write('\n'+(RUN/'JUDGE_REVIEW_NOTE.md').read_text())
    readme=RUN/'README.md'
    if not readme.read_text().startswith('当前任务已完成。'):
        readme.write_text('当前任务已完成。最终结果见 REPORT.md、FINAL_AUDIT.json 和 index.html；下文按历史保留失败预检及恢复过程。\n\n'+readme.read_text())
    # Bundle the actual executable sources, alongside their frozen task manifest.
    source_files=list((ROOT/'experiments/glm52_nonthinking_20261111').glob('*.py'))
    source_files += [ROOT/'experiments/strong_randomized_v3_20261109/metrics.py',
         ROOT/'experiments/anti_shortcut_20261107/protocol.py', ROOT/'src/analysis.py',
         ROOT/'src/sample_tags.py', ROOT/'src/response_json.py', ROOT/'src/judge_prompts.py']
    for source in source_files:
        dest=RUN/'executed_sources'/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(source.read_bytes())
    save(RUN/'ORIGINAL_14MODEL_REFERENCE.json',dict(source=str(REF/'RESULTS.json'),
         source_sha256=hashlib.sha256((REF/'RESULTS.json').read_bytes()).hexdigest(),
         frozen_original_points=read(REF/'RESULTS.json')['points']))
    pid = read(RUN / 'JUDGE_LAUNCH.json')['pid']
    command=subprocess.run(['ps','-p',str(pid),'-o','args='],capture_output=True,text=True).stdout
    if 'glm52_nonthinking_20261111/judge.py'in command:
        os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            state=subprocess.run(['ps','-p',str(pid),'-o','stat='],capture_output=True,text=True).stdout.strip()
            if not state or state.startswith('Z'):break
            time.sleep(1)
    files=[p for p in RUN.rglob('*')if p.is_file()and p.suffix not in ['.zip','.lock','.tmp']and not p.name.endswith('.log')and p.name not in ['FILES_SHA256.json','FINAL_PACKAGE.json']]
    hashes={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest()for p in files}
    save(RUN/'FILES_SHA256.json',hashes)
    archive=RUN/'GLM52_nonthinking_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED)as z:
        for p in files:z.write(p,str(p.relative_to(RUN)))
        z.write(RUN/'FILES_SHA256.json','FILES_SHA256.json')
    save(RUN/'FINAL_PACKAGE.json',dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files)+1))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    lock=(RUN/'analysis.lock').open('a')
    import fcntl
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        status=cycle(args.plot)
        print(json.dumps(status),flush=True)
        if status['status']=='FINAL':
            if not args.plot:cycle(True)
            finalize(status)
            break
        if not args.watch:break
        time.sleep(30)
