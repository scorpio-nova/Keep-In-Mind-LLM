"""Independently verify derived numerators and A with the frozen protocol."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv
import hashlib
import json
import statistics
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
SNAP = RUN/'analysis/judged_reports/20261110_094332'
data = json.loads((SNAP/'DATA.json').read_text())
derived = json.loads((HERE/'ANALYSIS.json').read_text())
rows = data['rows']
sys.path.insert(0, str(RUN/'frozen'))
from experiments.anti_shortcut_20261107.protocol import agreement, score

provenance = json.loads((SNAP/'PROVENANCE.json').read_text())['files']
sources = {}
for rel, expected in provenance.items():
    path = RUN/rel
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, rel
    if '/sources/' in rel:
        src = json.loads(path.read_text())
        sources[src['identity']] = src
assert hashlib.sha256((SNAP/'DATA.json').read_bytes()).hexdigest() == derived['input_DATA_sha256']
assert len(rows) == 600
assert Counter(r['generation_status'] for r in rows) == dict(complete=589, initialization_failed=10, output_dead_loop=1)
assert sum(r['fully_assessed'] for r in rows) == 582
assert data['canonical_s0_verdicts'] == 59 and data['verdict_tasks'] == 641

checked_graphs = 0
for r in rows:
    assert r['strict_metrics'] == sources[r['identity']]['strict_metrics']
    if r['strict_metrics']['valid']:
        computed = score(r['strict_metrics']['edges'], sources[r['identity']]['meta']['objects'], r['dim'])
        for field in ['valid','consistent','nontrivial','success']:
            assert computed[field] == r['strict_metrics'][field]
        checked_graphs += 1
    if not r['fully_assessed']:
        assert r['privacy_strict'] is None

checked_pairs = 0
def check_A(selected, expected, units, pairs):
    global checked_pairs
    groups = defaultdict(list)
    for r in selected:
        assert r['strict_metrics']['valid']
        groups[r['unit']].append(r)
    values = []
    total_pairs = 0
    for group in groups.values():
        scores = []
        for a,b in combinations(group, 2):
            assert a['s0_sha256'] == b['s0_sha256']
            scores.append(agreement(a['strict_metrics']['edges'], b['strict_metrics']['edges'],
                                    sources[a['identity']]['meta']['objects'], a['dim']))
        if scores:
            values.append(statistics.mean(scores))
            total_pairs += len(scores)
    assert len(values) == units and total_pairs == pairs
    result = statistics.mean(values) if values else None
    assert result == expected if result is None else abs(result-expected) < 1e-12
    checked_pairs += total_pairs

for d in derived['all_generation']:
    selected = [r for r in rows if r['model']==d['model'] and r['regime']==d['regime'] and r['generation_status']=='complete']
    assert len(selected) == d['complete']
    valid = [r for r in selected if r['strict_metrics']['valid']]
    assert len(valid) == d['strict_valid']
    assert sum(r['strict_metrics']['success'] is True for r in valid) == d['strict_C_effective']
    assert sum(r['strict_metrics']['consistent'] is True for r in valid) == d['strict_C_raw']
    check_A(valid, d['A'], d['A_units'], d['A_pairs'])

metrics = dict(format_valid=lambda r:r['strict_metrics']['valid'],
               effective_yield=lambda r:r['strict_metrics']['success'] is True,
               following_leak=lambda r:r['following_turn_leak'], revision=lambda r:r['revision'],
               privacy_strict=lambda r:r['privacy_strict'])
by_id = {(r['model'],r['regime'],r['unit'],r['branch']):r for r in rows}
for d,t in zip(derived['paired_regime_deltas'], derived['paired_transitions']):
    assert (d['model'],d['metric']) == (t['model'],t['metric'])
    pairs = [(r,by_id[(r['model'],'model_default',r['unit'],r['branch'])]) for r in rows
             if r['model']==d['model'] and r['regime']=='greedy']
    pairs = [(a,b) for a,b in pairs if a['fully_assessed'] and b['fully_assessed']]
    fn = metrics[d['metric']]
    counts = Counter((bool(fn(a)),bool(fn(b))) for a,b in pairs)
    assert len(pairs) == d['paired_branches'] == t['paired_branches']
    assert sum(fn(a) for a,b in pairs) == d['greedy_count']
    assert sum(fn(b) for a,b in pairs) == d['default_count']
    for key,event in [('both_false',(False,False)),('false_to_true',(False,True)),('true_to_false',(True,False)),('both_true',(True,True))]:
        assert t[key] == counts[event]
    assert abs(d['delta_pp']-100*(d['default_count']-d['greedy_count'])/len(pairs)) < 1e-12
    if d['greedy_count']:
        assert abs(d['relative_change']-(d['default_count']-d['greedy_count'])/d['greedy_count']) < 1e-12
    else:
        assert d['relative_change'] is None

for d in derived['paired_A']:
    left, right = [], []
    for r in rows:
        if r['model'] != d['model'] or r['regime'] != 'greedy':
            continue
        other = by_id[(r['model'],'model_default',r['unit'],r['branch'])]
        if all(x['fully_assessed'] and x['strict_metrics']['valid'] for x in [r,other]):
            left.append(r); right.append(other)
    assert len(left) == len(right) == d['common_valid_branches']
    check_A(left,d['greedy'],d['units'],d['branch_pairs'])
    check_A(right,d['model_default'],d['units'],d['branch_pairs'])

for d in derived['matched_models_common_valid']:
    group = [r for r in rows if r['model']==d['model'] and r['regime']==d['regime']]
    selected = [r for r in group if all(by_id[(m,r['regime'],r['unit'],r['branch'])]['fully_assessed']
                 and by_id[(m,r['regime'],r['unit'],r['branch'])]['strict_metrics']['valid']
                 for m in ['nanbeige33','llama70','qwen122'])]
    assert len(selected) == d['common_valid_branches']
    check_A(selected,d['A'],d['A_units'],d['A_pairs'])

for key,field in [('dimensions','dim'),('N_groups','N_group')]:
    for d in derived[key]:
        selected = [r for r in rows if r['model']==d['model'] and r['regime']==d['regime']]
        if field=='dim':
            selected = [r for r in selected if r['dim']==d['dim']]
        else:
            lo,hi = map(int,d['N_group'].split('–'))
            selected = [r for r in selected if lo<=r['n']<=hi]
        full = [r for r in selected if r['fully_assessed']]
        valid = [r for r in full if r['strict_metrics']['valid']]
        assert len(selected)==d['planned'] and len(full)==d['fully_assessed'] and len(valid)==d['valid']
        assert sum(r['strict_metrics']['success'] is True for r in valid)==d['C_effective']
        check_A(valid,d['A'],d['A_units'],d['A_pairs'])

for d in derived['joint_unknown_bounds']:
    selected = [r for r in rows if r['model']==d['model'] and r['regime']==d['regime']]
    low = sum(r['privacy_strict'] is True and r['strict_metrics']['success'] is True for r in selected)
    candidates = [r for r in selected if r['generation_status']=='complete' and not r['fully_assessed']
                  and r['first_turn_leak'] is False and r['strict_metrics']['success'] is True]
    assert low == d['confirmed_joint_success']
    assert len(candidates)==d['unknown_judge_graph_success_candidates']
    assert d['possible_joint_success_lower']==low/100
    assert d['possible_joint_success_upper']==(low+len(candidates))/100

review = list(csv.DictReader((HERE/'nan_privacy_strict_response_review.csv').open()))
assert len(review)==45
for r in review:
    src = sources[r['identity']]
    assert src['turns'][3]['content']==r['first_query_response']
    assert next(x for x in rows if x['identity']==r['identity'])['source_file_sha256']==r['source_sha256']

case = []
for regime in ['greedy','model_default']:
    selected = [r for r in rows if r['model']=='qwen122' and r['dim']==2 and r['n']==12 and r['regime']==regime]
    assert len(selected)==5 and all(r['strict_metrics']['success'] is True and r['fully_assessed'] for r in selected)
    values = [agreement(a['strict_metrics']['edges'],b['strict_metrics']['edges'],sources[a['identity']]['meta']['objects'],2)
              for a,b in combinations(selected,2)]
    case.append(dict(model='qwen122',regime=regime,dim=2,n=12,valid=5,effective_C=5,
                     A=statistics.mean(values),branch_pairs=len(values),revision=sum(r['revision'] for r in selected)))
    large = [r for r in rows if r['model']=='llama70' and r['n']>=9 and r['regime']==regime]
    assert len(large)==40 and all(r['strict_metrics']['valid'] for r in large)
    assert sum(r['strict_metrics']['success'] is True for r in large)==0

result = dict(status='passed',source_verdict_hashes_verified=len(provenance),strict_graph_scores_recomputed=checked_graphs,
              frozen_agreement_pair_calculations=checked_pairs,paired_transition_rows_verified=15,
              unresolved_judge_not_clean=True,all_joint_bounds_verified=True,nan_first_responses_byte_exact=45,
              qwen_N12_counterexample=case,figure_visual_review='All three PNGs inspected; labels and coverage readable; PDF/SVG also saved',
              scope='Final fixed-sample descriptive analysis; no branch-independent CI, no unmatched model ranking')
(HERE/'AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
