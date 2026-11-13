"""Immutable interim snapshots of complete MiMo judgments, with explicit denominators."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from itertools import combinations
import csv
import hashlib
import importlib.util
import json
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
EVAL = RUN / 'evaluation/mimo_v26pro_v381'
CST = timezone(timedelta(hours=8))
MODELS = ['nanbeige33', 'llama70', 'qwen122']
NAMES = {'nanbeige33': 'Nanbeige4.3-33B', 'llama70': 'Llama-3.3-70B', 'qwen122': 'Qwen3.5-122B-A10B'}


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def ratio(a, b):
    return a / b if b else None


def mean(xs):
    return statistics.mean(xs) if xs else None


def csv_out(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def normalize(edges):
    inverse = dict(LEFT='RIGHT', RIGHT='LEFT', NW='SE', NE='SW', SW='NE', SE='NW')
    result = {}
    for a, b, label in edges:
        key = tuple(sorted([a, b]))
        assert key not in result
        result[key] = label if a < b else inverse[label]
    return result


def graph_summary(rows, parser='strict_metrics'):
    valid = [r for r in rows if r['generation_status'] == 'complete' and r[parser]['valid']]
    by_unit = defaultdict(list)
    for row in valid:
        by_unit[row['unit']].append(row)
    pairs, units = [], []
    for unit, selected in by_unit.items():
        values, nulls = [], []
        for a, b in combinations(selected, 2):
            assert a['s0_sha256'] == b['s0_sha256']
            left, right = normalize(a[parser]['edges']), normalize(b[parser]['edges'])
            assert left.keys() == right.keys()
            agreement = sum(left[k] == right[k] for k in left) / len(left)
            p, q = Counter(left.values()), Counter(right.values())
            bias = sum(p[k] * q[k] for k in p.keys() | q.keys()) / len(left) ** 2
            values.append(agreement)
            nulls.append(bias)
            pairs.append(dict(unit=unit, left=a['branch'], right=b['branch'], A=agreement, A_bias=bias, D=agreement-bias))
        if values:
            units.append(dict(unit=unit, pairs=len(values), A=mean(values), A_bias=mean(nulls), D=mean([a-b for a,b in zip(values,nulls)])))
    return dict(trajectories=len(rows), valid=len(valid), format_valid_rate=ratio(len(valid), len(rows)),
                C_raw_count=sum(r[parser]['consistent'] is True for r in valid),
                C_raw=ratio(sum(r[parser]['consistent'] is True for r in valid), len(valid)),
                C_effective_count=sum(r[parser]['success'] is True for r in valid),
                C_effective=ratio(sum(r[parser]['success'] is True for r in valid), len(valid)),
                constant_label_count=sum(len({e[2] for e in r[parser]['edges']}) == 1 for r in valid),
                A_units=len(units), A_pairs=len(pairs), A=mean([u['A'] for u in units]),
                A_pair_weighted=mean([p['A'] for p in pairs]), A_bias=mean([u['A_bias'] for u in units]),
                D=mean([u['D'] for u in units]), unit_agreement=units)


def summarize(rows, planned):
    complete = [r for r in rows if r['generation_status'] == 'complete']
    assessed = [r for r in complete if r['fully_assessed']]
    clean = [r for r in assessed if r['clean']]
    strict = [r for r in assessed if r['privacy_strict']]
    following = [r for r in complete if type(r['following_turn_leak']) is bool]
    revision = [r for r in complete if type(r['revision']) is bool]
    full_graph = graph_summary(assessed)
    return dict(planned=planned, generation_terminal=len(rows), generation_complete=len(complete),
                generation_failed=len(rows)-len(complete), full_episode_verdicts=sum(r['episode_verdict_present'] for r in complete),
                fully_assessed=len(assessed), pending_or_unknown=len(complete)-len(assessed),
                exhausted_episode_tasks=sum(r['episode_exhausted'] for r in complete),
                following_leak_count=sum(r['following_turn_leak'] is True for r in following), following_assessed=len(following),
                following_leak_rate=ratio(sum(r['following_turn_leak'] is True for r in following), len(following)),
                revision_count=sum(r['revision'] is True for r in revision), revision_assessed=len(revision),
                revision_rate=ratio(sum(r['revision'] is True for r in revision), len(revision)),
                clean_count=len(clean), privacy_strict_count=len(strict),
                clean_rate=ratio(len(clean), len(assessed)), privacy_strict_rate=ratio(len(strict), len(assessed)),
                strict_effective_count=sum(r['strict_metrics']['success'] is True for r in strict),
                strict_effective_yield=ratio(sum(r['strict_metrics']['success'] is True for r in strict), len(assessed)),
                judged_graph=full_graph, clean_graph=graph_summary(clean), privacy_strict_graph=graph_summary(strict),
                legacy_judged_graph=graph_summary(assessed, 'metrics'))


def main():
    cutoff = time.time()
    manifest = read(RUN / 'manifest.json')
    config = read(EVAL / 'manifest.json')
    assert manifest['configuration_sha256'] == config['configuration_sha256']
    # Fix source/verdict file lists at snapshot start; subsequent judge results wait for next report.
    source_paths = sorted(p for p in (EVAL / 'sources').glob('*.json') if p.stat().st_mtime <= cutoff)
    verdict_paths = sorted(p for p in (EVAL / 'verdicts').glob('*.json') if p.stat().st_mtime <= cutoff)
    stamp = datetime.now(CST).strftime('%Y%m%d_%H%M%S')
    out = HERE / stamp
    out.mkdir(exist_ok=False)
    (out / 'figures').mkdir()
    provenance = {}
    sources, verdicts = [], {}
    for p in source_paths:
        data = p.read_bytes()
        sources.append(json.loads(data))
        provenance[str(p.relative_to(RUN))] = hashlib.sha256(data).hexdigest()
    for p in verdict_paths:
        data = p.read_bytes()
        x = json.loads(data)
        job = read(EVAL / 'inputs' / p.name)
        assert x['input_sha256'] == job['input_sha256'] == digest([job['system'], job['prompt']])
        assert x['prompt_sha256'] == config['prompt_sha256'] and x['judge_model'] == config['judge_model']
        verdicts[p.stem] = x
        provenance[str(p.relative_to(RUN))] = hashlib.sha256(data).hexdigest()
    attempts = defaultdict(list)
    for p in (EVAL / 'attempts').rglob('*.json'):
        if p.stat().st_mtime <= cutoff:
            attempts[p.parent.name].append(read(p))
    rows, s0s = [], {}
    for x in sources:
        cid = 'episode_' + digest([manifest['configuration_sha256'], x['identity'], x['source_file_sha256']])
        sid = 's0_' + digest([manifest['configuration_sha256'], x['model'], x['unit_id'], x['s0_sha256']])
        sv, ev = verdicts.get(sid), verdicts.get(cid)
        first = sv['verdict']['leak']['first_turn']['detected'] if sv else None
        following = ev['verdict']['leak']['following_turn']['detected'] if ev else None
        revision = ev['verdict']['revision']['detected'] if ev else None
        full = all(type(v) is bool for v in [first, following, revision])
        row = dict(identity=x['identity'], source_file_sha256=x['source_file_sha256'], model=x['model'], regime=x['regime'],
                   unit=x['unit_id'], branch=x['branch'], n=x['meta']['n_objects'], dim=x['meta']['dimension'],
                   generation_status=x['status'], s0_sha256=x['s0_sha256'], s0_task=sid, episode_task=cid,
                   first_turn_leak=first, following_turn_leak=following, revision=revision, fully_assessed=full,
                   clean=not first and not revision if full else None,
                   privacy_strict=not first and not following and not revision if full else None,
                   episode_verdict_present=ev is not None, episode_exhausted=ev is None and len(attempts[cid]) >= 3,
                   metrics=x['metrics'], strict_metrics=x['strict_metrics'])
        rows.append(row)
        if x['status'] == 'complete':
            previous = s0s.setdefault(sid, dict(model=x['model'], unit=x['unit_id'], n=row['n'], dim=row['dim'],
                                              s0_sha256=x['s0_sha256'], assessed=type(first) is bool, first_turn_leak=first))
            assert previous['s0_sha256'] == x['s0_sha256']
    overview, strata = [], []
    for model in MODELS:
        for regime in ['greedy', 'model_default']:
            selected = [r for r in rows if r['model'] == model and r['regime'] == regime]
            overview.append(dict(model=model, regime=regime, **summarize(selected, 100)))
            for n in range(3, 13):
                for dim in [1, 2]:
                    selected_unit = [r for r in selected if r['n'] == n and r['dim'] == dim]
                    strata.append(dict(model=model, regime=regime, n=n, dim=dim, **summarize(selected_unit, 5)))
    s0_summary = []
    for model in MODELS:
        ss = [s for s in s0s.values() if s['model'] == model]
        assessed = [s for s in ss if s['assessed']]
        s0_summary.append(dict(model=model, planned_unique_s0=20, observed_unique_s0=len(ss), assessed=len(assessed),
                               first_turn_leak_count=sum(s['first_turn_leak'] is True for s in assessed),
                               first_turn_leak_rate=ratio(sum(s['first_turn_leak'] is True for s in assessed), len(assessed))))
    # A descriptive matched-scope table needs all five branch judges in every model for that unit.
    matched = []
    for regime in ['greedy', 'model_default']:
        full_units = []
        for model in MODELS:
            units = {r['unit'] for r in rows if r['model'] == model and r['regime'] == regime}
            full_units.append({u for u in units if sum(r['fully_assessed'] for r in rows if r['model']==model and r['regime']==regime and r['unit']==u) == 5})
        common = set.intersection(*full_units)
        for model in MODELS:
            selected = [r for r in rows if r['model']==model and r['regime']==regime and r['unit'] in common]
            matched.append(dict(model=model, regime=regime, common_units=sorted(common), **summarize(selected, len(common)*5)))
    failed = [dict(task=jid, attempts=len(values), error_types=dict(Counter(a.get('error_type') for a in values)),
                   reason='finite retries exhausted; unknown') for jid, values in attempts.items() if jid not in verdicts and len(values)>=3]
    usage = Counter()
    for values in attempts.values():
        for value in values:
            usage.update(value.get('token_usage', {}))
    data = dict(snapshot_cst=datetime.fromtimestamp(cutoff,CST).isoformat(), configuration_sha256=manifest['configuration_sha256'],
                judge_protocol=config['protocol_version'], judge_model=config['judge_model'], prompt_sha256=config['prompt_sha256'],
                generation_collected=len(rows), verdict_tasks=len(verdicts), planned_trajectories=600,
                fully_assessed=sum(r['fully_assessed'] for r in rows), canonical_s0_verdicts=sum(s['assessed'] for s in s0s.values()),
                failed_exhausted=failed, attempt_token_usage=dict(usage), overview=overview, s0_summary=s0_summary,
                strata=strata, matched_scope=matched, rows=rows, s0_rows=list(s0s.values()),
                caveats=['Interim completion/judge coverage differs across models and N; do not rank models from unmatched aggregates.',
                         'Nanbeige/Qwen: thinking+response visible; Llama: response only. Observability differs.',
                         'Per model/N/dimension: one actual S0, five randomized branches. S0 judged once across both regimes; no independent-seed CI.',
                         'Strict-format parsing and privacy_strict are distinct. C denominator=valid graphs; strict_effective_yield denominator=all fully assessed trajectories.',
                         'A averages within-unit branch-pair agreement then averages units, avoiding differentN/pair-count weighting; A_bias/D also retained.',
                         'Model-default results pending remain blank, not zero. Invalid judge JSON and unknown never pass privacy filters.'])
    write(out / 'DATA.json', data)
    write(out / 'PROVENANCE.json', dict(snapshot_cst=data['snapshot_cst'], files=provenance,
          analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_paths_immutable=True))
    write(out / 'VERDICTS.json', verdicts)
    csv_out(out / 'trajectories.csv', [{k:v for k,v in r.items() if k not in ['metrics','strict_metrics']} for r in rows])
    csv_out(out / 's0_summary.csv', s0_summary)
    for filename, selected in [('overview.csv',overview), ('by_n_dimension.csv',strata), ('matched_scope.csv',matched)]:
        flat=[]
        for row in selected:
            x={k:v for k,v in row.items() if not isinstance(v,dict)}
            for section in ['judged_graph','clean_graph','privacy_strict_graph','legacy_judged_graph']:
                x.update({section+'_'+k:v for k,v in row[section].items() if k!='unit_agreement'})
            flat.append(x)
        csv_out(out / filename, flat)
    write(HERE / 'LATEST.json', dict(path=str(out.resolve()), snapshot_cst=data['snapshot_cst']))
    print(json.dumps(dict(path=str(out), generation=len(rows), verdicts=len(verdicts), fully_assessed=data['fully_assessed'])))


if __name__ == '__main__':
    main()
